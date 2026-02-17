"""visualize.py — plot training curves and confusion matrix"""
import matplotlib.pyplot as plt, numpy as np

def plot_training_curves(tl,vl,ta,va,save_path="training_curves.png"):
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(12,4)); e=range(1,len(tl)+1)
    ax1.plot(e,tl,label="Train"); ax1.plot(e,vl,label="Val"); ax1.set_title("Loss"); ax1.legend()
    ax2.plot(e,ta,label="Train"); ax2.plot(e,va,label="Val"); ax2.set_title("AUC"); ax2.legend()
    plt.tight_layout(); plt.savefig(save_path)
