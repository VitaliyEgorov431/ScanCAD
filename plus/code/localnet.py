"""Shared convolution block for the wall refiner."""
from pathlib import Path
import argparse, io, json, zipfile, time, random
import cv2, numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
cv2.setNumThreads(1)
torch.set_num_threads(2)

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.SiLU())
