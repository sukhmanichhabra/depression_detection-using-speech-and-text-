import os
import re
from pathlib import Path

import torch
import librosa
import pandas as pd
from torch.utils.data import Dataset
from transformers import AlbertTokenizer


def _guess_sep(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        header = f.readline()
    return ";" if header.count(";") > header.count(",") else ","


def _feature_key(file_name: str) -> str:
    match = re.match(r"^\d+_(.+)$", file_name)
    return match.group(1) if match else file_name


class DepressionDataset(Dataset):
    def __init__(
        self,
        split_file,
        base_dir,
        tokenizer_name="albert-base-v2",
        max_len=512,
        sr=16000,
        max_audio_sec=None,
        feature_cache_dir=None,
        feature_schema=None,
        feature_keys=None,
        feature_dim=None,
    ):
        self.df = pd.read_csv(split_file)
        self.base_dir = Path(base_dir)
        self.extracted_dir = self.base_dir / "extracted"
        self.tokenizer = AlbertTokenizer.from_pretrained(tokenizer_name)
        self.max_len = max_len
        self.sr = sr

        if max_audio_sec is None:
            env_max_audio = os.getenv("MAX_AUDIO_SEC")
            max_audio_sec = float(env_max_audio) if env_max_audio else None
        self.max_audio_sec = max_audio_sec

        self.feature_cache_dir = (
            Path(feature_cache_dir)
            if feature_cache_dir is not None
            else self.base_dir / "feature_cache"
        )
        self.feature_cache_dir.mkdir(parents=True, exist_ok=True)

        self.label_col = self._resolve_label_column(self.df)
        if feature_schema is None or feature_keys is None or feature_dim is None:
            self.feature_schema, self.feature_keys, self.feature_dim = self._build_feature_schema()
        else:
            self.feature_schema = feature_schema
            self.feature_keys = feature_keys
            self.feature_dim = feature_dim
        self.records = self._build_records()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]

        text = self._load_transcript_text(record["transcript_path"])
        encoded = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )

        wav = self._load_audio(record["audio_path"])
        feature_vec = self._load_feature_vector(record["participant_id"], record["features_dir"])
        label = torch.tensor(record["label"], dtype=torch.float32)

        return (
            encoded["input_ids"].squeeze(0),
            encoded["attention_mask"].squeeze(0),
            wav,
            feature_vec,
            label,
        )

    def _resolve_label_column(self, df: pd.DataFrame) -> str:
        if "PHQ8_Binary" in df.columns:
            return "PHQ8_Binary"
        if "label" in df.columns:
            return "label"
        raise ValueError("No label column found (expected PHQ8_Binary or label).")

    def _build_records(self):
        records = []
        for _, row in self.df.iterrows():
            participant_id = str(row["Participant_ID"]) if "Participant_ID" in row else str(row["participant_id"])
            label = float(row[self.label_col])

            participant_dir = self.extracted_dir / participant_id
            transcript_path = participant_dir / f"{participant_id}_Transcript.csv"
            audio_path = self._find_audio_path(participant_dir, participant_id)
            features_dir = participant_dir / "features"

            records.append(
                {
                    "participant_id": participant_id,
                    "label": label,
                    "transcript_path": transcript_path,
                    "audio_path": audio_path,
                    "features_dir": features_dir,
                }
            )
        return records

    def _find_audio_path(self, participant_dir: Path, participant_id: str) -> Path:
        candidates = list(participant_dir.glob("*_AUDIO.wav"))
        if candidates:
            return candidates[0]

        pid_numeric = participant_id.split("_")[0]
        candidate = participant_dir / f"{pid_numeric}_AUDIO.wav"
        if candidate.exists():
            return candidate

        raise FileNotFoundError(f"No audio file found for {participant_id} in {participant_dir}")

    def _load_transcript_text(self, transcript_path: Path) -> str:
        if not transcript_path.exists():
            return ""
        df = pd.read_csv(transcript_path)
        if "Text" not in df.columns:
            return ""
        return " ".join(df["Text"].dropna().astype(str).tolist())

    def _load_audio(self, audio_path: Path) -> torch.Tensor:
        wav, _ = librosa.load(audio_path, sr=self.sr)
        if self.max_audio_sec is not None:
            max_samples = int(self.sr * self.max_audio_sec)
            wav = wav[:max_samples]
        return torch.tensor(wav, dtype=torch.float32)

    def _build_feature_schema(self):
        schema = {}

        if "Participant_ID" in self.df.columns:
            participant_ids = self.df["Participant_ID"].astype(str).tolist()
        elif "participant_id" in self.df.columns:
            participant_ids = self.df["participant_id"].astype(str).tolist()
        else:
            raise ValueError("No participant id column found (expected Participant_ID or participant_id).")

        for participant_id in participant_ids:
            features_dir = self.extracted_dir / participant_id / "features"
            if not features_dir.exists():
                continue
            for feature_path in sorted(features_dir.glob("*.csv")):
                key = _feature_key(feature_path.name)
                sep = _guess_sep(feature_path)
                try:
                    head = pd.read_csv(feature_path, sep=sep, nrows=5)
                except Exception:
                    continue
                if head.empty:
                    continue
                numeric_cols = []
                for col in head.columns:
                    series = pd.to_numeric(head[col], errors="coerce")
                    if series.notna().any():
                        numeric_cols.append(col)
                if not numeric_cols:
                    continue
                if key not in schema:
                    schema[key] = list(numeric_cols)
                else:
                    for col in numeric_cols:
                        if col not in schema[key]:
                            schema[key].append(col)

        feature_keys = sorted(schema.keys())
        stats_per_col = 2  # mean + std
        feature_dim = sum(len(schema[key]) * stats_per_col for key in feature_keys)
        return schema, feature_keys, feature_dim

    def _load_feature_vector(self, participant_id: str, features_dir: Path) -> torch.Tensor:
        cache_path = self.feature_cache_dir / f"{participant_id}_features.pt"
        if cache_path.exists():
            cached = torch.load(cache_path)
            if cached.numel() == self.feature_dim:
                return cached

        pid_numeric = participant_id.split("_")[0]
        vectors = []
        for key in self.feature_keys:
            cols = self.feature_schema[key]
            feature_path = features_dir / f"{pid_numeric}_{key}"
            if not feature_path.exists():
                feature_path = features_dir / f"{participant_id}_{key}"
            if not feature_path.exists():
                vectors.append(torch.zeros(len(cols) * 2, dtype=torch.float32))
                continue

            sep = _guess_sep(feature_path)
            try:
                df = pd.read_csv(feature_path, sep=sep, usecols=lambda c: c in cols)
            except Exception:
                vectors.append(torch.zeros(len(cols) * 2, dtype=torch.float32))
                continue

            df = df.apply(pd.to_numeric, errors="coerce")
            means = df.mean(axis=0, skipna=True)
            stds = df.std(axis=0, skipna=True)

            stats = []
            for col in cols:
                mean_val = float(means.get(col, 0.0)) if pd.notna(means.get(col, 0.0)) else 0.0
                std_val = float(stds.get(col, 0.0)) if pd.notna(stds.get(col, 0.0)) else 0.0
                stats.extend([mean_val, std_val])

            vectors.append(torch.tensor(stats, dtype=torch.float32))

        feature_vec = torch.cat(vectors, dim=0) if vectors else torch.zeros(0, dtype=torch.float32)
        torch.save(feature_vec, cache_path)
        return feature_vec

# Hotfix: handle missing audio files gracefully
