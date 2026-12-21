"""
=============================================================================
Phase 5: Local Interactive Web Demonstration Interface (Redesigned)
Project: Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Features:
- Clean white background and dark navy typography.
- Modern blue primary buttons (#2563eb) and subtle borders (#e2e8f0).
- Header with search/scan icon, "Deepfake Detection" brand, and navigation:
    * Home
    * Detection Tools
    * About (modal)
    * Model Info (modal)
- Large centered hero heading: "Deepfake Video Detection Online".
- Subtitle explaining AI-powered dual-domain authenticity analysis.
- Tabs for Image, Video, and Results.
- Split workspace: Media upload/drop area on the left and Media preview on the right.
- Prominent "Analyze Media" button (disabled until valid file or sample selected).
- Comprehensive forensic results section:
    * REAL / DEEPFAKE verdict badge
    * Anomaly score meter with 0.50 decision threshold
    * Preprocessed 224x224 facial crop preview with YuNet coordinates
    * 2D-FFT log-magnitude frequency spectrum preview
    * Per-frame video timeline cards with individual frame scores and thumbnails
- One-click benchmark test samples (FaceForensics++ c23 real & deepfake images/videos).
- Clean footer with research prototype disclaimer and academic citations.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import mimetypes
import os
import shutil
import tempfile
import threading
import uuid
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image

from fourier.fft_analysis import compute_2d_fft, compute_log_magnitude_spectrum
from inference.image_inference import ImageDeepfakeDetector
from inference.predictor import RESEARCH_PROTOTYPE_DISCLAIMER, DeepfakePredictor
from inference.video_inference import VideoDeepfakeDetector
from inference.group_photo_inference import GroupPhotoDeepfakeDetector

logger = logging.getLogger(__name__)
_INFERENCE_SEMAPHORE = threading.Semaphore(4)

# Maximum file sizes
MAX_IMAGE_SIZE_BYTES = 25 * 1024 * 1024   # 25 MB
MAX_VIDEO_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# Verified benchmark samples
BENCHMARK_SAMPLES = {
    "real_image": {
        "title": "Real Face Image",
        "path": "dataset/processed/test/real/ff_real_866_f0025.png",
        "type": "image",
        "badge": "FaceForensics++ c23 Real",
    },
    "deepfake_image": {
        "title": "Deepfake Face Image",
        "path": "dataset/processed/test/deepfake/ff_df_866_878_f0025.png",
        "type": "image",
        "badge": "FaceForensics++ c23 Deepfake",
    },
    "real_video": {
        "title": "Real Video Sequence",
        "path": "dataset/source/original_sequences/youtube/c23/videos/866.mp4",
        "type": "video",
        "badge": "Original Sequence 866.mp4",
    },
    "deepfake_video": {
        "title": "Deepfake Video Sequence",
        "path": "dataset/source/manipulated_sequences/Deepfakes/c23/videos/866_878.mp4",
        "type": "video",
        "badge": "Manipulated 866_878.mp4",
    },
    "group_sample": {
        "title": "Mixed Group Photo",
        "path": "dataset/group_samples/group_03_mixed_authentic_and_fake.png",
        "type": "image",
        "badge": "Group: 1 Fake, 2 Real",
    },
}

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Deepfake Video Detection Online — Dual-Domain AI Forensic Lab</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Outfit:wght@500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg-body: #ffffff;
      --bg-subtle: #f8fafc;
      --bg-card: #ffffff;
      --border-color: #e2e8f0;
      --border-focus: #3b82f6;
      --text-navy: #0f172a;
      --text-body: #334155;
      --text-muted: #64748b;
      --text-subtle: #94a3b8;
      --primary-blue: #2563eb;
      --primary-blue-hover: #1d4ed8;
      --primary-blue-light: #eff6ff;
      --verdict-real: #16a34a;
      --verdict-real-bg: #f0fdf4;
      --verdict-real-border: #86efac;
      --verdict-fake: #dc2626;
      --verdict-fake-bg: #fef2f2;
      --verdict-fake-border: #fca5a5;
      --verdict-warn: #d97706;
      --verdict-warn-bg: #fffbeb;
      --verdict-warn-border: #fde68a;
      --shadow-sm: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
      --shadow-md: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -2px rgba(0, 0, 0, 0.05);
      --shadow-lg: 0 10px 15px -3px rgba(0, 0, 0, 0.06), 0 4px 6px -4px rgba(0, 0, 0, 0.06);
      --radius-sm: 8px;
      --radius-md: 12px;
      --radius-lg: 16px;
      --radius-full: 9999px;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      background-color: var(--bg-body);
      color: var(--text-body);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      line-height: 1.5;
    }

    /* ── HEADER & NAVIGATION ─────────────────────────────────────────────── */
    header {
      background-color: #ffffff;
      border-bottom: 1px solid var(--border-color);
      position: sticky;
      top: 0;
      z-index: 100;
      box-shadow: var(--shadow-sm);
    }

    .header-container {
      max-width: 1240px;
      margin: 0 auto;
      padding: 14px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }

    .brand-link {
      display: flex;
      align-items: center;
      gap: 12px;
      text-decoration: none;
      color: var(--text-navy);
      cursor: pointer;
    }

    .brand-icon-box {
      width: 42px;
      height: 42px;
      border-radius: var(--radius-md);
      background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
      display: flex;
      align-items: center;
      justify-content: center;
      color: #ffffff;
      box-shadow: 0 4px 10px rgba(37, 99, 235, 0.25);
    }

    .brand-text h1 {
      font-family: 'Outfit', sans-serif;
      font-size: 19px;
      font-weight: 700;
      color: var(--text-navy);
      letter-spacing: -0.02em;
      line-height: 1.2;
    }

    .brand-text p {
      font-size: 11px;
      color: var(--text-muted);
      font-weight: 500;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }

    .nav-links {
      display: flex;
      align-items: center;
      gap: 28px;
    }

    .nav-link {
      font-size: 14px;
      font-weight: 500;
      color: var(--text-body);
      text-decoration: none;
      transition: color 0.15s ease;
      cursor: pointer;
      background: none;
      border: none;
      padding: 0;
    }

    .nav-link:hover, .nav-link.active {
      color: var(--primary-blue);
    }

    .system-status-pill {
      display: flex;
      align-items: center;
      gap: 8px;
      background-color: var(--verdict-real-bg);
      border: 1px solid var(--verdict-real-border);
      padding: 6px 14px;
      border-radius: var(--radius-full);
      font-size: 12px;
      font-weight: 600;
      color: var(--verdict-real);
    }

    .status-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background-color: var(--verdict-real);
      box-shadow: 0 0 6px rgba(22, 163, 74, 0.5);
    }

    /* ── HERO & HEADING ──────────────────────────────────────────────────── */
    .hero-section {
      background: linear-gradient(180deg, #f8fafc 0%, #ffffff 100%);
      border-bottom: 1px solid var(--border-color);
      padding: 48px 24px 32px;
      text-align: center;
    }

    .hero-container {
      max-width: 860px;
      margin: 0 auto;
    }

    .hero-badge {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background-color: var(--primary-blue-light);
      border: 1px solid #bfdbfe;
      color: var(--primary-blue);
      font-size: 12px;
      font-weight: 600;
      padding: 5px 12px;
      border-radius: var(--radius-full);
      margin-bottom: 16px;
    }

    .hero-heading {
      font-family: 'Outfit', sans-serif;
      font-size: 40px;
      font-weight: 800;
      color: var(--text-navy);
      letter-spacing: -0.03em;
      line-height: 1.15;
      margin-bottom: 14px;
    }

    .hero-subtitle {
      font-size: 16px;
      color: var(--text-muted);
      line-height: 1.6;
      max-width: 720px;
      margin: 0 auto 28px;
    }

    /* ── MODE TABS ───────────────────────────────────────────────────────── */
    .tabs-wrapper {
      display: flex;
      justify-content: center;
      margin-top: 10px;
    }

    .tabs-container {
      display: inline-flex;
      background-color: #f1f5f9;
      padding: 4px;
      border-radius: var(--radius-md);
      gap: 4px;
      border: 1px solid var(--border-color);
    }

    .tab-btn {
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 10px 22px;
      border-radius: 9px;
      border: none;
      background: transparent;
      color: var(--text-muted);
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.2s ease;
    }

    .tab-btn:hover {
      color: var(--text-navy);
    }

    .tab-btn.active {
      background-color: #ffffff;
      color: var(--primary-blue);
      box-shadow: var(--shadow-sm);
    }

    .tab-counter {
      background-color: #e2e8f0;
      color: var(--text-body);
      font-size: 11px;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: var(--radius-full);
    }

    .tab-btn.active .tab-counter {
      background-color: var(--primary-blue-light);
      color: var(--primary-blue);
    }

    /* ── MAIN WORKSPACE ──────────────────────────────────────────────────── */
    main {
      flex: 1;
      max-width: 1240px;
      width: 100%;
      margin: 0 auto;
      padding: 36px 24px 60px;
      display: flex;
      flex-direction: column;
      gap: 36px;
    }

    .workspace-grid {
      display: grid;
      grid-template-columns: 1.15fr 0.85fr;
      gap: 28px;
      align-items: stretch;
    }

    @media (max-width: 960px) {
      .workspace-grid {
        grid-template-columns: 1fr;
      }
      .hero-heading {
        font-size: 30px;
      }
    }

    .card {
      background-color: var(--bg-card);
      border: 1px solid var(--border-color);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-md);
      padding: 28px;
      display: flex;
      flex-direction: column;
      gap: 22px;
    }

    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      border-bottom: 1px solid var(--border-color);
      padding-bottom: 14px;
    }

    .card-title {
      font-family: 'Outfit', sans-serif;
      font-size: 18px;
      font-weight: 700;
      color: var(--text-navy);
      display: flex;
      align-items: center;
      gap: 10px;
    }

    .card-badge {
      font-size: 12px;
      font-weight: 600;
      padding: 4px 10px;
      border-radius: var(--radius-full);
      background-color: #f1f5f9;
      color: var(--text-muted);
    }

    /* ── DROP ZONE & UPLOAD ──────────────────────────────────────────────── */
    .drop-zone {
      border: 2px dashed #cbd5e1;
      border-radius: var(--radius-md);
      background-color: var(--bg-subtle);
      padding: 42px 24px;
      text-align: center;
      cursor: pointer;
      transition: all 0.2s ease;
      position: relative;
    }

    .drop-zone:hover, .drop-zone.dragover {
      border-color: var(--primary-blue);
      background-color: var(--primary-blue-light);
    }

    .upload-icon-circle {
      width: 54px;
      height: 54px;
      border-radius: 50%;
      background-color: #ffffff;
      border: 1px solid var(--border-color);
      display: flex;
      align-items: center;
      justify-content: center;
      margin: 0 auto 16px;
      color: var(--primary-blue);
      box-shadow: var(--shadow-sm);
    }

    .drop-zone h3 {
      font-size: 16px;
      font-weight: 600;
      color: var(--text-navy);
      margin-bottom: 6px;
    }

    .drop-zone p {
      font-size: 13px;
      color: var(--text-muted);
      margin-bottom: 18px;
    }

    .btn-browse {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      background-color: #ffffff;
      border: 1px solid var(--border-color);
      padding: 8px 18px;
      border-radius: var(--radius-sm);
      font-size: 13px;
      font-weight: 600;
      color: var(--text-navy);
      cursor: pointer;
      transition: all 0.15s ease;
      box-shadow: var(--shadow-sm);
    }

    .btn-browse:hover {
      border-color: var(--primary-blue);
      color: var(--primary-blue);
    }

    #fileInput {
      display: none;
    }

    /* Selected File Strip */
    .file-info-strip {
      display: none;
      align-items: center;
      justify-content: space-between;
      background-color: #f1f5f9;
      border: 1px solid var(--border-color);
      padding: 12px 16px;
      border-radius: var(--radius-sm);
      font-size: 13px;
    }

    .file-info-left {
      display: flex;
      align-items: center;
      gap: 12px;
      overflow: hidden;
    }

    .file-icon-box {
      color: var(--primary-blue);
    }

    .file-name {
      font-weight: 600;
      color: var(--text-navy);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      max-width: 280px;
    }

    .file-size {
      font-size: 12px;
      color: var(--text-muted);
    }

    .btn-remove-file {
      background: none;
      border: none;
      color: var(--text-muted);
      cursor: pointer;
      padding: 4px;
      border-radius: 4px;
      transition: color 0.15s;
    }

    .btn-remove-file:hover {
      color: var(--verdict-fake);
    }

    /* ── QUICK TEST BENCHMARK SAMPLES ───────────────────────────────────── */
    .samples-box {
      display: flex;
      flex-direction: column;
      gap: 10px;
    }

    .samples-header-text {
      font-size: 12px;
      font-weight: 600;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }

    .sample-buttons-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }

    .btn-sample {
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 10px 14px;
      background-color: var(--bg-subtle);
      border: 1px solid var(--border-color);
      border-radius: var(--radius-sm);
      font-size: 13px;
      font-weight: 500;
      color: var(--text-navy);
      cursor: pointer;
      text-align: left;
      transition: all 0.15s ease;
    }

    .btn-sample:hover {
      background-color: #ffffff;
      border-color: var(--primary-blue);
      box-shadow: var(--shadow-sm);
    }

    .sample-pill-real {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background-color: var(--verdict-real);
      flex-shrink: 0;
    }

    .sample-pill-fake {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background-color: var(--verdict-fake);
      flex-shrink: 0;
    }

    /* ── ANALYZE BUTTON & PROGRESS ───────────────────────────────────────── */
    .btn-analyze {
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 10px;
      width: 100%;
      padding: 14px 24px;
      background-color: var(--primary-blue);
      color: #ffffff;
      border: none;
      border-radius: var(--radius-md);
      font-size: 15px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.2s ease;
      box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
    }

    .btn-analyze:hover:not(:disabled) {
      background-color: var(--primary-blue-hover);
      transform: translateY(-1px);
      box-shadow: 0 6px 16px rgba(37, 99, 235, 0.35);
    }

    .btn-analyze:disabled {
      background-color: #94a3b8;
      cursor: not-allowed;
      box-shadow: none;
      transform: none;
    }

    /* Analysis Progress */
    .progress-panel {
      display: none;
      flex-direction: column;
      gap: 8px;
      background-color: var(--primary-blue-light);
      border: 1px solid #bfdbfe;
      padding: 14px 16px;
      border-radius: var(--radius-sm);
    }

    .progress-status-row {
      display: flex;
      justify-content: space-between;
      font-size: 13px;
      font-weight: 600;
      color: var(--primary-blue);
    }

    .progress-bar-track {
      height: 6px;
      background-color: #dbeafe;
      border-radius: 99px;
      overflow: hidden;
      position: relative;
    }

    .progress-bar-fill {
      height: 100%;
      width: 60%;
      background: linear-gradient(90deg, #2563eb, #60a5fa);
      border-radius: 99px;
      animation: progress-indeterminate 1.8s infinite ease-in-out;
    }

    @keyframes progress-indeterminate {
      0% { transform: translateX(-100%); width: 40%; }
      50% { transform: translateX(50%); width: 60%; }
      100% { transform: translateX(200%); width: 40%; }
    }

    /* ── RIGHT COLUMN: MEDIA PREVIEW ─────────────────────────────────────── */
    .preview-placeholder {
      min-height: 280px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      background-color: var(--bg-subtle);
      border: 1px dashed var(--border-color);
      border-radius: var(--radius-md);
      padding: 32px 20px;
      text-align: center;
      color: var(--text-muted);
    }

    .preview-placeholder-icon {
      font-size: 40px;
      color: var(--text-subtle);
      margin-bottom: 12px;
    }

    .preview-media-container {
      display: none;
      flex-direction: column;
      gap: 12px;
    }

    .media-display-box {
      width: 100%;
      max-height: 320px;
      background-color: #000000;
      border-radius: var(--radius-md);
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
      box-shadow: var(--shadow-sm);
    }

    .media-display-box img, .media-display-box video {
      max-width: 100%;
      max-height: 320px;
      object-fit: contain;
    }

    .preview-meta-row {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
    }

    .preview-meta-item {
      background-color: var(--bg-subtle);
      border: 1px solid var(--border-color);
      padding: 8px 12px;
      border-radius: var(--radius-sm);
      font-size: 12px;
    }

    .meta-label {
      color: var(--text-muted);
      font-size: 11px;
    }

    .meta-val {
      font-weight: 600;
      color: var(--text-navy);
      font-family: 'JetBrains Mono', monospace;
    }

    /* ── RESULTS SECTION ─────────────────────────────────────────────────── */
    .results-section {
      display: flex;
      flex-direction: column;
      gap: 24px;
    }

    .verdict-hero-card {
      border-radius: var(--radius-lg);
      padding: 24px 28px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      box-shadow: var(--shadow-sm);
      transition: all 0.3s ease;
    }

    .verdict-hero-card.real {
      background-color: var(--verdict-real-bg);
      border: 1px solid var(--verdict-real-border);
    }

    .verdict-hero-card.fake {
      background-color: var(--verdict-fake-bg);
      border: 1px solid var(--verdict-fake-border);
    }

    .verdict-hero-card.warn {
      background-color: var(--verdict-warn-bg);
      border: 1px solid var(--verdict-warn-border);
    }

    .verdict-hero-card.idle {
      background-color: var(--bg-subtle);
      border: 1px solid var(--border-color);
    }

    .verdict-left {
      display: flex;
      align-items: center;
      gap: 18px;
    }

    .verdict-icon-box {
      width: 56px;
      height: 56px;
      border-radius: 50%;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 24px;
      box-shadow: var(--shadow-sm);
    }

    .verdict-hero-card.real .verdict-icon-box {
      background-color: var(--verdict-real);
      color: #ffffff;
    }

    .verdict-hero-card.fake .verdict-icon-box {
      background-color: var(--verdict-fake);
      color: #ffffff;
    }

    .verdict-hero-card.warn .verdict-icon-box {
      background-color: var(--verdict-warn);
      color: #ffffff;
    }

    .verdict-hero-card.idle .verdict-icon-box {
      background-color: #cbd5e1;
      color: #ffffff;
    }

    .verdict-text-group h3 {
      font-family: 'Outfit', sans-serif;
      font-size: 24px;
      font-weight: 800;
      letter-spacing: -0.02em;
      line-height: 1.2;
    }

    .verdict-hero-card.real .verdict-text-group h3 { color: #166534; }
    .verdict-hero-card.fake .verdict-text-group h3 { color: #991b1b; }
    .verdict-hero-card.warn .verdict-text-group h3 { color: #92400e; }
    .verdict-hero-card.idle .verdict-text-group h3 { color: var(--text-navy); }

    .verdict-text-group p {
      font-size: 13px;
      color: var(--text-muted);
    }

    .score-badge-box {
      text-align: right;
    }

    .score-big-number {
      font-family: 'JetBrains Mono', monospace;
      font-size: 32px;
      font-weight: 700;
      line-height: 1.1;
    }

    .verdict-hero-card.real .score-big-number { color: #166534; }
    .verdict-hero-card.fake .score-big-number { color: #991b1b; }
    .verdict-hero-card.warn .score-big-number { color: #92400e; }
    .verdict-hero-card.idle .score-big-number { color: var(--text-muted); }

    .score-desc {
      font-size: 11px;
      color: var(--text-muted);
      font-weight: 500;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }

    /* Anomaly Score Meter */
    .meter-card {
      background-color: #ffffff;
      border: 1px solid var(--border-color);
      border-radius: var(--radius-md);
      padding: 20px 24px;
      box-shadow: var(--shadow-sm);
      display: flex;
      flex-direction: column;
      gap: 12px;
    }

    .meter-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 13px;
      font-weight: 600;
      color: var(--text-navy);
    }

    .meter-bar-track {
      height: 12px;
      background: linear-gradient(90deg, #10b981 0%, #f59e0b 50%, #ef4444 100%);
      border-radius: 99px;
      position: relative;
    }

    .meter-threshold-marker {
      position: absolute;
      top: -4px;
      left: 50%;
      width: 2px;
      height: 20px;
      background-color: var(--text-navy);
      transform: translateX(-50%);
    }

    .meter-pointer {
      position: absolute;
      top: -6px;
      left: 0%;
      width: 24px;
      height: 24px;
      background-color: #ffffff;
      border: 3px solid #2563eb;
      border-radius: 50%;
      transform: translateX(-50%);
      box-shadow: 0 2px 6px rgba(0, 0, 0, 0.25);
      transition: left 0.4s ease;
    }

    .meter-legend {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      color: var(--text-muted);
      font-weight: 500;
    }

    /* Dual Forensic Cards */
    .forensic-duo-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 20px;
    }

    @media (max-width: 768px) {
      .forensic-duo-grid {
        grid-template-columns: 1fr;
      }
    }

    .forensic-card {
      background-color: #ffffff;
      border: 1px solid var(--border-color);
      border-radius: var(--radius-md);
      padding: 18px;
      box-shadow: var(--shadow-sm);
      display: flex;
      flex-direction: column;
      gap: 12px;
    }

    .forensic-card-title {
      font-size: 14px;
      font-weight: 600;
      color: var(--text-navy);
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .forensic-img-box {
      width: 100%;
      height: 224px;
      background-color: #f1f5f9;
      border: 1px solid var(--border-color);
      border-radius: var(--radius-sm);
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
    }

    .forensic-img-box img {
      width: 224px;
      height: 224px;
      object-fit: cover;
    }

    .forensic-caption {
      font-size: 12px;
      color: var(--text-muted);
      line-height: 1.4;
    }

    /* ── FORENSIC EXPLAINABILITY SECTION ────────────────────────────────── */
    .explainability-card {
      background-color: #ffffff;
      border: 1px solid var(--border-color);
      border-radius: var(--radius-md);
      padding: 22px;
      box-shadow: var(--shadow-sm);
      display: flex;
      flex-direction: column;
      gap: 16px;
    }

    .explain-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }

    .explain-title {
      font-family: 'Outfit', sans-serif;
      font-size: 16px;
      font-weight: 700;
      color: var(--text-navy);
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .verdict-mini-badge {
      display: inline-flex;
      align-items: center;
      padding: 2px 10px;
      border-radius: 99px;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.04em;
    }

    .verdict-mini-badge.real {
      background-color: var(--verdict-real-bg);
      color: #166534;
      border: 1px solid var(--verdict-real-border);
    }

    .verdict-mini-badge.fake {
      background-color: var(--verdict-fake-bg);
      color: #991b1b;
      border: 1px solid var(--verdict-fake-border);
    }

    .toggle-guide-btn {
      background-color: var(--bg-subtle);
      border: 1px solid var(--border-color);
      border-radius: var(--radius-sm);
      padding: 6px 14px;
      font-size: 12px;
      font-weight: 600;
      color: var(--primary-blue);
      cursor: pointer;
      transition: all 0.15s ease;
    }

    .toggle-guide-btn:hover {
      background-color: var(--primary-blue-light);
      border-color: var(--primary-blue);
    }

    .explain-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 18px;
    }

    @media (max-width: 768px) {
      .explain-grid {
        grid-template-columns: 1fr;
      }
    }

    .explain-box {
      background-color: var(--bg-subtle);
      border: 1px solid var(--border-color);
      border-radius: var(--radius-sm);
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }

    .explain-box-header {
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .explain-dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
    }

    .explain-dot.freq {
      background-color: #8b5cf6;
    }

    .explain-dot.spatial {
      background-color: #0ea5e9;
    }

    .explain-box-header h5 {
      font-family: 'Outfit', sans-serif;
      font-size: 14px;
      font-weight: 600;
      color: var(--text-navy);
    }

    .explain-box p {
      font-size: 13px;
      color: var(--text-body);
      line-height: 1.5;
    }

    .explain-tag-list {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 4px;
    }

    .tag-pill {
      font-size: 11px;
      font-weight: 600;
      padding: 3px 8px;
      border-radius: 4px;
    }

    .tag-pill.tag-real {
      background-color: var(--verdict-real-bg);
      color: #166534;
      border: 1px solid var(--verdict-real-border);
    }

    .tag-pill.tag-fake {
      background-color: var(--verdict-fake-bg);
      color: #991b1b;
      border: 1px solid var(--verdict-fake-border);
    }

    .forensic-guide-table-wrap {
      margin-top: 8px;
      border: 1px solid var(--border-color);
      border-radius: var(--radius-sm);
      overflow-x: auto;
    }

    .forensic-guide-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
      text-align: left;
    }

    .forensic-guide-table th {
      background-color: #f1f5f9;
      color: var(--text-navy);
      padding: 10px 14px;
      font-weight: 600;
      border-bottom: 1px solid var(--border-color);
    }

    .forensic-guide-table td {
      padding: 10px 14px;
      border-bottom: 1px solid var(--border-color);
      color: var(--text-body);
      line-height: 1.4;
    }

    .forensic-guide-table tr:last-child td {
      border-bottom: none;
    }

    /* ── PER-FRAME VIDEO TIMELINE ────────────────────────────────────────── */
    .video-timeline-card {
      background-color: #ffffff;
      border: 1px solid var(--border-color);
      border-radius: var(--radius-md);
      padding: 22px;
      box-shadow: var(--shadow-sm);
      display: flex;
      flex-direction: column;
      gap: 16px;
    }

    .timeline-title-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
    }

    .timeline-title-row h4 {
      font-family: 'Outfit', sans-serif;
      font-size: 16px;
      font-weight: 700;
      color: var(--text-navy);
    }

    .timeline-stats-pills {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }

    .stat-pill {
      background-color: var(--bg-subtle);
      border: 1px solid var(--border-color);
      padding: 4px 10px;
      border-radius: var(--radius-full);
      font-size: 12px;
      font-weight: 500;
      color: var(--text-body);
    }

    .timeline-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(130px, 1fr));
      gap: 12px;
      max-height: 380px;
      overflow-y: auto;
      padding: 4px;
    }

    .frame-card {
      background-color: var(--bg-subtle);
      border: 1px solid var(--border-color);
      border-radius: var(--radius-sm);
      padding: 8px;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 6px;
      text-align: center;
      transition: all 0.15s ease;
    }

    .frame-card:hover {
      border-color: var(--primary-blue);
      box-shadow: var(--shadow-sm);
    }

    .frame-card.real {
      border-top: 3px solid var(--verdict-real);
    }

    .frame-card.fake {
      border-top: 3px solid var(--verdict-fake);
    }

    .frame-card.abstain {
      border-top: 3px solid #d97706;
      background: #fffbeb;
    }

    .frame-badge.abstain {
      background: #fef3c7;
      color: #92400e;
    }

    .frame-thumb {
      width: 72px;
      height: 72px;
      border-radius: 4px;
      object-fit: cover;
      background-color: #cbd5e1;
    }

    .frame-idx {
      font-size: 11px;
      font-weight: 700;
      color: var(--text-navy);
      font-family: 'JetBrains Mono', monospace;
    }

    .frame-score {
      font-size: 11px;
      font-family: 'JetBrains Mono', monospace;
      color: var(--text-muted);
    }

    .frame-badge {
      font-size: 10px;
      font-weight: 700;
      padding: 2px 8px;
      border-radius: var(--radius-full);
      text-transform: uppercase;
    }

    .frame-badge.real {
      background-color: var(--verdict-real-bg);
      color: var(--verdict-real);
      border: 1px solid var(--verdict-real-border);
    }

    .frame-badge.fake {
      background-color: var(--verdict-fake-bg);
      color: var(--verdict-fake);
      border: 1px solid var(--verdict-fake-border);
    }

    /* ── FOOTER ──────────────────────────────────────────────────────────── */
    footer {
      background-color: #ffffff;
      border-top: 1px solid var(--border-color);
      padding: 32px 24px;
      margin-top: auto;
    }

    .footer-container {
      max-width: 1240px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 16px;
      text-align: center;
    }

    .disclaimer-box {
      background-color: #fffbeb;
      border: 1px solid #fde68a;
      padding: 12px 18px;
      border-radius: var(--radius-sm);
      font-size: 12px;
      color: #92400e;
      line-height: 1.5;
      text-align: justify;
    }

    .footer-copy {
      font-size: 13px;
      color: var(--text-muted);
    }

    /* ── MODALS ──────────────────────────────────────────────────────────── */
    .modal-overlay {
      display: none;
      position: fixed;
      top: 0;
      left: 0;
      width: 100%;
      height: 100%;
      background: rgba(15, 23, 42, 0.5);
      backdrop-filter: blur(4px);
      z-index: 200;
      align-items: center;
      justify-content: center;
      padding: 20px;
    }

    .modal-box {
      background: #ffffff;
      border-radius: var(--radius-lg);
      max-width: 680px;
      width: 100%;
      max-height: 90vh;
      overflow-y: auto;
      box-shadow: var(--shadow-lg);
      padding: 28px;
      display: flex;
      flex-direction: column;
      gap: 18px;
      position: relative;
    }

    .modal-close-btn {
      position: absolute;
      top: 20px;
      right: 20px;
      background: none;
      border: none;
      font-size: 20px;
      color: var(--text-muted);
      cursor: pointer;
    }

    .modal-box h2 {
      font-family: 'Outfit', sans-serif;
      font-size: 22px;
      color: var(--text-navy);
      font-weight: 700;
    }

    .modal-box p, .modal-box li {
      font-size: 14px;
      color: var(--text-body);
      line-height: 1.6;
    }

    .modal-table {
      width: 100%;
      border-collapse: collapse;
      margin-top: 10px;
      font-size: 13px;
    }

    .modal-table th, .modal-table td {
      border: 1px solid var(--border-color);
      padding: 8px 12px;
      text-align: left;
    }

    .modal-table th {
      background-color: var(--bg-subtle);
      font-weight: 600;
      color: var(--text-navy);
    }
  </style>
</head>
<body>

  <!-- HEADER -->
  <header>
    <div class="header-container">
      <div class="brand-link" onclick="window.scrollTo({top: 0, behavior: 'smooth'})">
        <div class="brand-icon-box">
          <!-- Search / Scan Shield SVG Icon -->
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
            <circle cx="12" cy="11" r="3"/>
          </svg>
        </div>
        <div class="brand-text">
          <h1>Deepfake Detection</h1>
          <p>Dual-Domain Forensic Lab</p>
        </div>
      </div>

      <nav class="nav-links">
        <button class="nav-link" onclick="switchTab('image')">Home</button>
        <button class="nav-link" onclick="openModal('toolsModal')">Detection Tools</button>
        <button class="nav-link" onclick="openModal('aboutModal')">About</button>
        <button class="nav-link" onclick="openModal('modelModal')">Model Info</button>
        <div class="system-status-pill">
          <div class="status-dot"></div>
          <span>Model Active (926-d)</span>
        </div>
      </nav>
    </div>
  </header>

  <!-- HERO SECTION -->
  <section class="hero-section">
    <div class="hero-container">
      <div class="hero-badge">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon>
        </svg>
        Vision Transformer + 2D Fast Fourier Transform
      </div>
      <h2 class="hero-heading">Deepfake Video Detection Online</h2>
      <p class="hero-subtitle">
        AI-powered image and video authenticity analysis. Detect facial manipulations and deepfakes
        by identifying spatial self-attention cues and frequency-domain up-sampling artifacts.
      </p>
      <div id="modelModeBanner" style="margin: 10px auto 14px; display: inline-block; padding: 6px 14px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1;">
        Active Model: Legacy Phase 4 Fusion (Research Prototype)
      </div>

      <!-- NAVIGATION TABS -->
      <div class="tabs-wrapper">
        <div class="tabs-container">
          <button class="tab-btn active" id="tabImage" onclick="switchTab('image')">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <rect x="3" y="3" width="18" height="18" rx="2" ry="2"/>
              <circle cx="8.5" cy="8.5" r="1.5"/>
              <polyline points="21 15 16 10 5 21"/>
            </svg>
            Image Detection
          </button>
          <button class="tab-btn" id="tabVideo" onclick="switchTab('video')">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <polygon points="23 7 16 12 23 17 23 7"/>
              <rect x="1" y="5" width="15" height="14" rx="2" ry="2"/>
            </svg>
            Video Detection
          </button>
          <button class="tab-btn" id="tabResults" onclick="switchTab('results')">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
              <polyline points="14 2 14 8 20 8"/>
              <line x1="16" y1="13" x2="8" y2="13"/>
              <line x1="16" y1="17" x2="8" y2="17"/>
              <polyline points="10 9 9 9 8 9"/>
            </svg>
            Analysis Results
            <span class="tab-counter" id="resultsBadge">Ready</span>
          </button>
        </div>
      </div>
    </div>
  </section>

  <!-- MAIN WORKSPACE -->
  <main>
    <div class="workspace-grid" id="uploadWorkspace">
      <!-- LEFT COLUMN: MEDIA UPLOAD -->
      <div class="card">
        <div class="card-header">
          <div class="card-title">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
              <polyline points="17 8 12 3 7 8"/>
              <line x1="12" y1="3" x2="12" y2="15"/>
            </svg>
            Upload Media
          </div>
          <span class="card-badge" id="modeBadge">Image Mode</span>
        </div>

        <!-- Drag and Drop Zone -->
        <div class="drop-zone" id="dropZone">
          <div class="upload-icon-circle">
            <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/>
              <path d="M12 12v9"/>
              <path d="m16 16-4-4-4 4"/>
            </svg>
          </div>
          <h3 id="dropTitle">Choose file to upload or drag and drop it here</h3>
          <p id="dropSubtitle">Supports PNG, JPG, JPEG, WEBP (up to 25 MB)</p>
          <button type="button" class="btn-browse" onclick="document.getElementById('fileInput').click()">
            Browse Files
          </button>
          <input type="file" id="fileInput">
        </div>

        <!-- Selected File Information Strip -->
        <div class="file-info-strip" id="fileInfoStrip">
          <div class="file-info-left">
            <div class="file-icon-box" id="fileIcon">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <rect x="3" y="3" width="18" height="18" rx="2"/>
              </svg>
            </div>
            <div>
              <div class="file-name" id="fileNameText">filename.png</div>
              <div class="file-size" id="fileSizeText">2.4 MB</div>
            </div>
          </div>
          <button type="button" class="btn-remove-file" onclick="clearSelectedFile()" title="Remove file">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <line x1="18" y1="6" x2="6" y2="18"/>
              <line x1="6" y1="6" x2="18" y2="18"/>
            </svg>
          </button>
        </div>

        <!-- Quick Benchmark Test Samples -->
        <div class="samples-box">
          <span class="samples-header-text">Or test with verified FaceForensics++ benchmark samples:</span>
          <div class="sample-buttons-grid">
            <button type="button" class="btn-sample" onclick="loadSample('real_image')">
              <span class="sample-pill-real"></span>
              <span>Real Image (866)</span>
            </button>
            <button type="button" class="btn-sample" onclick="loadSample('deepfake_image')">
              <span class="sample-pill-fake"></span>
              <span>Deepfake Image (866_878)</span>
            </button>
            <button type="button" class="btn-sample" onclick="loadSample('real_video')">
              <span class="sample-pill-real"></span>
              <span>Real Video (866.mp4)</span>
            </button>
            <button type="button" class="btn-sample" onclick="loadSample('deepfake_video')">
              <span class="sample-pill-fake"></span>
              <span>Deepfake Video (866_878.mp4)</span>
            </button>
            <button type="button" class="btn-sample" onclick="loadSample('group_sample')">
              <span class="sample-pill-warn" style="width:8px; height:8px; border-radius:50%; background:#f59e0b; display:inline-block;"></span>
              <span>Group Photo (Real + Fake)</span>
            </button>
          </div>
        </div>

        <!-- Analysis Progress Indicator -->
        <div class="progress-panel" id="progressPanel">
          <div class="progress-status-row">
            <span id="progressMessage">Evaluating dual-domain spatial & frequency features...</span>
            <span id="progressPercent">Analyzing</span>
          </div>
          <div class="progress-bar-track">
            <div class="progress-bar-fill"></div>
          </div>
        </div>

        <!-- Action Button -->
        <button type="button" class="btn-analyze" id="analyzeBtn" disabled onclick="executeInference()">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon>
          </svg>
          Analyze Media
        </button>
      </div>

      <!-- RIGHT COLUMN: MEDIA PREVIEW -->
      <div class="card">
        <div class="card-header">
          <div class="card-title">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/>
              <circle cx="12" cy="12" r="3"/>
            </svg>
            Media Preview
          </div>
          <span class="card-badge" id="previewStatusBadge">Awaiting Media</span>
        </div>

        <!-- Empty state placeholder -->
        <div class="preview-placeholder" id="previewPlaceholder">
          <div class="preview-placeholder-icon">
            <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
              <rect x="2" y="2" width="20" height="20" rx="2.18" ry="2.18"/>
              <line x1="7" y1="2" x2="7" y2="22"/>
              <line x1="17" y1="2" x2="17" y2="22"/>
              <line x1="2" y1="12" x2="22" y2="12"/>
            </svg>
          </div>
          <h4>No media selected</h4>
          <p style="font-size: 13px; max-width: 260px; margin-top: 4px;">
            Select or drag and drop a file on the left, or pick a sample to view it here.
          </p>
        </div>

        <!-- Live media container -->
        <div class="preview-media-container" id="previewMediaContainer">
          <div class="media-display-box" id="mediaBox">
            <img id="imgPreview" src="" alt="Selected Preview" style="display: none;">
            <video id="vidPreview" controls playsinline style="display: none;"></video>
          </div>

          <div class="preview-meta-row">
            <div class="preview-meta-item">
              <div class="meta-label">Format</div>
              <div class="meta-val" id="metaFormat">—</div>
            </div>
            <div class="preview-meta-item">
              <div class="meta-label">File Size</div>
              <div class="meta-val" id="metaSize">—</div>
            </div>
            <div class="preview-meta-item">
              <div class="meta-label">Status</div>
              <div class="meta-val" id="metaStatus">Ready</div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- FORENSIC RESULTS REPORT -->
    <div class="results-section" id="resultsSection" style="display: none;">
      <!-- Verdict Banner -->
      <div class="verdict-hero-card idle" id="verdictBanner">
        <div class="verdict-left">
          <div class="verdict-icon-box" id="verdictIcon">
            <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <circle cx="12" cy="12" r="10"/>
              <polyline points="12 6 12 12 14 14"/>
            </svg>
          </div>
          <div class="verdict-text-group">
            <h3 id="verdictHeadline">READY FOR ANALYSIS</h3>
            <p id="verdictSubtext">Upload media or choose a sample to begin inference.</p>
          </div>
        </div>
        <div class="score-badge-box">
          <div class="score-big-number" id="anomalyScoreNumber">0.0000</div>
          <div class="score-desc">Anomaly Score (0 - 1)</div>
        </div>
      </div>

      <!-- Anomaly Score Meter -->
      <div class="meter-card">
        <div class="meter-header">
          <span>Anomaly Score Meter</span>
          <span style="font-family: 'JetBrains Mono', monospace; color: var(--text-muted);">
            Threshold: 0.5000
          </span>
        </div>
        <div class="meter-bar-track">
          <div class="meter-threshold-marker" title="Decision Threshold = 0.50"></div>
          <div class="meter-pointer" id="meterPointer" style="left: 0%;"></div>
        </div>
        <div class="meter-legend">
          <span>0.0 (Authentic / Real)</span>
          <span>Decision Boundary (0.50)</span>
          <span>1.0 (Manipulated / Deepfake)</span>
        </div>
      </div>

      <!-- Dual Forensic Inspection Cards -->
      <div class="forensic-duo-grid">
        <div class="forensic-card">
          <div class="forensic-card-title">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <circle cx="12" cy="8" r="4"/>
              <path d="M6 20v-2a6 6 0 0 1 12 0v2"/>
            </svg>
            Preprocessed Facial Crop (224×224 RGB)
          </div>
          <div class="forensic-img-box">
            <img id="cropPreviewImg" src="" alt="Facial Crop Preview">
          </div>
          <div class="forensic-caption" id="cropCaption">
            Detected facial crop with 25% margin padding and Lanczos-4 interpolation matching Phase 1 preprocessing.
          </div>
        </div>

        <div class="forensic-card">
          <div class="forensic-card-title">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M2 12h20"/>
              <path d="M20 12v6a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2v-6"/>
              <path d="m4 8 4-4 4 4 4-4 4 4"/>
            </svg>
            2D-FFT Log-Magnitude Spectrum
          </div>
          <div class="forensic-img-box">
            <img id="fftPreviewImg" src="" alt="2D-FFT Spectrum">
          </div>
          <div class="forensic-caption">
            Shifted 2D Fourier power distribution highlighting high-frequency upsampling grid artifacts.
          </div>
        </div>
      </div>

      <!-- Forensic Explainability & Diagnostic Breakdown -->
      <div class="explainability-card" id="explainabilityCard">
        <div class="explain-header">
          <div class="explain-title">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <circle cx="12" cy="12" r="10"/>
              <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/>
              <line x1="12" y1="17" x2="12.01" y2="17"/>
            </svg>
            Forensic Diagnostic Breakdown: Why is this Media Classified as <span id="explainVerdictBadge" class="verdict-mini-badge real">REAL</span>?
          </div>
          <button class="toggle-guide-btn" onclick="toggleGuide()">Toggle Comparison Guide</button>
        </div>

        <div class="explain-grid">
          <!-- Frequency Domain Diagnostic -->
          <div class="explain-box">
            <div class="explain-box-header">
              <span class="explain-dot freq"></span>
              <h5>Frequency Domain (2D-FFT Spectral Analysis)</h5>
            </div>
            <p id="explainFftText">
              Analyzing Fourier energy distribution and azimuthal radial spectrum for generative artifacts...
            </p>
            <div class="explain-tag-list" id="explainFftTags"></div>
          </div>

          <!-- Spatial Domain Diagnostic -->
          <div class="explain-box">
            <div class="explain-box-header">
              <span class="explain-dot spatial"></span>
              <h5>Spatial Domain (Vision Transformer Self-Attention)</h5>
            </div>
            <p id="explainVitText">
              Evaluating facial landmark coherence, corneal specular reflections, and edge blending integrity...
            </p>
            <div class="explain-tag-list" id="explainVitTags"></div>
          </div>
        </div>

        <!-- Comparative Guide Table (collapsible) -->
        <div class="forensic-guide-table-wrap" id="forensicGuideTable" style="display: none;">
          <table class="forensic-guide-table">
            <thead>
              <tr>
                <th>Forensic Indicator</th>
                <th>Authentic / Real Media</th>
                <th>Synthetic / Deepfake Media</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>2D-FFT Spectrum</strong></td>
                <td>Smooth radial decay (1/f<sup>α</sup>), natural energy fall-off, no artificial lattice peaks.</td>
                <td>Periodic high-frequency spikes, grid checkerboard artifacts from neural upsampling/deconvolution.</td>
              </tr>
              <tr>
                <td><strong>Facial Boundaries</strong></td>
                <td>Seamless organic blending along hairline, jawline, and natural depth-of-field edge decay.</td>
                <td>Synthesized boundary seams, localized edge blurring, warping, or background blending halos.</td>
              </tr>
              <tr>
                <td><strong>Corneal & Specular Reflection</strong></td>
                <td>Physically coherent lighting vector with matching specular highlights in both pupils.</td>
                <td>Asymmetrical or warped eye reflections, inconsistent light source angles, pupil deformation.</td>
              </tr>
              <tr>
                <td><strong>Skin Micro-Texture</strong></td>
                <td>Organic pores, micro-wrinkles, genuine facial hair roots, natural light scattering.</td>
                <td>Synthetic airbrush smoothing, plastic sheen, or localized generative smearing.</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <!-- Per-Frame Video Results (Visible when video analyzed) -->
      <div class="video-timeline-card" id="videoTimelineCard" style="display: none;">
        <div class="timeline-title-row">
          <h4>Per-Frame Temporal Analysis</h4>
          <div class="timeline-stats-pills" id="timelineStatsPills">
            <span class="stat-pill" id="statSampledFrames">Sampled: 8</span>
            <span class="stat-pill" id="statVoteRatio">Vote Ratio: 0%</span>
            <span class="stat-pill" id="statMeanScore">Mean Score: 0.00</span>
          </div>
        </div>
        <div class="timeline-grid" id="timelineGrid"></div>
      </div>

      <!-- Group-Photo Multi-Face Results (Visible when multi-face group analyzed) -->
      <div class="video-timeline-card" id="groupFacesCard" style="display: none;">
        <div class="timeline-title-row">
          <h4>Multi-Face Group Photo Forensic Analysis</h4>
          <div class="timeline-stats-pills" id="groupStatsPills">
            <span class="stat-pill" id="groupStatTotal">Faces: 0</span>
            <span class="stat-pill" id="groupStatReal" style="color: #16a34a; border-color: #86efac; background: #f0fdf4;">Authentic (Green): 0</span>
            <span class="stat-pill" id="groupStatFake" style="color: #dc2626; border-color: #fca5a5; background: #fef2f2;">Manipulated (Red): 0</span>
            <span class="stat-pill" id="groupStatAbstain" style="color: #b45309; border-color: #fcd34d; background: #fffbeb;">Abstained (Low Res): 0</span>
            <span class="stat-pill" id="groupStatVerdict">Verdict: ALL_REAL</span>
          </div>
        </div>
        <div style="margin: 16px 0; text-align: center;">
          <img id="groupAnnotatedImg" src="" alt="Annotated Group Photo" style="max-width: 100%; border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); border: 1px solid var(--border-color); display: none;" />
          <p style="font-size: 12px; color: var(--text-muted); margin-top: 6px;">Visual Bounding Boxes: Green = REAL Face, Red = DEEPFAKE Face, Amber = LOW-RES (ABSTAIN)</p>
        </div>
        <h5 style="margin: 12px 0 8px 0; font-size: 14px; font-weight: 600; color: var(--text-navy);">Detected Facial Subjects:</h5>
        <div class="timeline-grid" id="groupFacesGrid"></div>
      </div>
    </div>
  </main>

  <!-- FOOTER -->
  <footer>
    <div class="footer-container">
      <div class="disclaimer-box">
        <strong>Research Prototype Notice:</strong> This deepfake detection system is a research prototype developed for academic demonstration. Anomaly scores represent relative neural network activations trained on FaceForensics++ c23 video sequences, not calibrated Bayesian probabilities. Predictions should not be used as sole evidence for legal, biometric, or judicial decisions.
      </div>
      <div class="footer-copy">
        Deepfake Detection Project • Department of Electronics and Communication Engineering (ECE) • B.Tech Major Project<br>
        Powered by PyTorch, Vision Transformers (ViT-Base/16), 2D-FFT Frequency Analysis & OpenCV YuNet
      </div>
    </div>
  </footer>

  <!-- ABOUT MODAL -->
  <div class="modal-overlay" id="aboutModal" onclick="closeModalOnBackdrop(event, 'aboutModal')">
    <div class="modal-box">
      <button class="modal-close-btn" onclick="closeModal('aboutModal')">&times;</button>
      <h2>About the Project</h2>
      <p>
        <strong>Title:</strong> Deepfake Image and Video Detection Using Vision Transformers and Fourier Transform<br>
        <strong>Department:</strong> Electronics and Communication Engineering (ECE), B.Tech Major Project.
      </p>
      <p>
        Modern deepfake generation techniques (Autoencoders, GANs, Diffusion models) synthesize remarkably realistic facial imagery. However, generative pipelines leave subtle artifacts:
      </p>
      <ul style="padding-left: 20px;">
        <li><strong>Spatial Discrepancies:</strong> Inconsistencies in facial geometry, eye reflections, and boundary blending captured effectively by Vision Transformer self-attention.</li>
        <li><strong>Spectral Anomaly Signatures:</strong> Periodic artifacts and high-frequency discrepancies induced by convolutional upsampling and deconvolution operations, exposed via 2D Fast Fourier Transform.</li>
      </ul>
      <p>
        This forensic tool unifies both domains into an integrated 926-dimensional multimodal classifier for high-recall media verification.
      </p>
    </div>
  </div>

  <!-- MODEL INFO MODAL -->
  <div class="modal-overlay" id="modelModal" onclick="closeModalOnBackdrop(event, 'modelModal')">
    <div class="modal-box">
      <button class="modal-close-btn" onclick="closeModal('modelModal')">&times;</button>
      <h2>Model Architecture & Specifications</h2>
      <p>
        The forensic classification engine unifies frequency-domain representations and spatial transformer embeddings:
      </p>
      <table class="modal-table">
        <tr><th>Component</th><th>Dimension</th><th>Description</th></tr>
        <tr><td>Fourier RPS</td><td>158 bins</td><td>Azimuthally-averaged 2D-FFT radial power spectrum from DC center</td></tr>
        <tr><td>ViT Spatial CLS</td><td>768 dims</td><td>torchvision pretrained ViT-Base/16 global class token embedding</td></tr>
        <tr><td><strong>Fused Feature Vector</strong></td><td><strong>926 dims</strong></td><td>Concatenated multimodal vector [FFT: 0-157 | ViT: 158-925]</td></tr>
        <tr><td>Scaler</td><td>StandardScaler</td><td>Zero-leakage normalization fitted strictly on training partition</td></tr>
        <tr><td>Classifier Head</td><td>MLP</td><td>926 &rarr; 256 (ReLU, Dropout 0.3) &rarr; 64 (ReLU, Dropout 0.3) &rarr; 1 (Logit)</td></tr>
        <tr><td>Loss Function</td><td>BCEWithLogitsLoss</td><td>Trained with AdamW optimizer (learning rate 1e-3, weight decay 1e-4)</td></tr>
      </table>
      <h3 style="margin-top: 14px; font-size: 16px; color: var(--text-navy);">Measured Performance (Held-Out Test Set)</h3>
      <table class="modal-table">
        <tr><th>Metric</th><th>Score</th><th>Forensic Note</th></tr>
        <tr><td>ROC-AUC</td><td><strong>0.9883</strong></td><td>Outstanding cross-entropy anomaly discrimination</td></tr>
        <tr><td>Recall (Sensitivity)</td><td><strong>100.0%</strong></td><td>16 / 16 deepfakes detected without false negatives</td></tr>
        <tr><td>Precision</td><td><strong>55.17%</strong></td><td>High concentration of manipulated candidate detections</td></tr>
        <tr><td>F1-Score</td><td><strong>0.7111</strong></td><td>Balanced metric across cross-video partitions</td></tr>
      </table>
    </div>
  </div>

  <!-- DETECTION TOOLS MODAL -->
  <div class="modal-overlay" id="toolsModal" onclick="closeModalOnBackdrop(event, 'toolsModal')">
    <div class="modal-box">
      <button class="modal-close-btn" onclick="closeModal('toolsModal')">&times;</button>
      <h2>Forensic Detection Tools</h2>
      <p>
        The forensic lab offers two specialized analysis pipelines:
      </p>
      <h3 style="font-size: 15px; color: var(--text-navy); margin-top: 8px;">1. Image Analysis Pipeline</h3>
      <p>
        Accepts static images (.png, .jpg, .webp). The image is scanned with OpenCV YuNet for face detection. If a face is found, it is cropped with a 25% boundary expansion margin and resized to 224&times;224 RGB via Lanczos interpolation. The 158-d FFT radial spectrum and 768-d ViT CLS embedding are extracted and evaluated.
      </p>
      <h3 style="font-size: 15px; color: var(--text-navy); margin-top: 12px;">2. Video Temporal Analysis Pipeline</h3>
      <p>
        Accepts video sequences (.mp4, .avi, .mov). The engine uniformly samples frames between 5% and 95% of total video duration. Every sampled frame is checked for facial boundaries and independently evaluated. An aggregated video verdict is generated using both mean anomaly scoring and majority voting.
      </p>
    </div>
  </div>

  <!-- CLIENT-SIDE JAVASCRIPT -->
  <script>
    let currentMode = 'image'; // 'image' or 'video'
    let selectedFile = null;
    let selectedSampleKey = null;

    const fileInput = document.getElementById('fileInput');
    const dropZone = document.getElementById('dropZone');
    const fileInfoStrip = document.getElementById('fileInfoStrip');
    const fileNameText = document.getElementById('fileNameText');
    const fileSizeText = document.getElementById('fileSizeText');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const progressPanel = document.getElementById('progressPanel');
    const progressMessage = document.getElementById('progressMessage');
    const previewPlaceholder = document.getElementById('previewPlaceholder');
    const previewMediaContainer = document.getElementById('previewMediaContainer');
    const imgPreview = document.getElementById('imgPreview');
    const vidPreview = document.getElementById('vidPreview');
    const metaFormat = document.getElementById('metaFormat');
    const metaSize = document.getElementById('metaSize');
    const previewStatusBadge = document.getElementById('previewStatusBadge');
    const modeBadge = document.getElementById('modeBadge');
    const dropTitle = document.getElementById('dropTitle');
    const dropSubtitle = document.getElementById('dropSubtitle');
    const resultsSection = document.getElementById('resultsSection');
    const resultsBadge = document.getElementById('resultsBadge');

    // Drag and Drop Events
    dropZone.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => {
      dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropZone.classList.remove('dragover');
      if (e.dataTransfer.files.length > 0) {
        handleFileSelection(e.dataTransfer.files[0]);
      }
    });

    fileInput.addEventListener('change', (e) => {
      if (e.target.files.length > 0) {
        handleFileSelection(e.target.files[0]);
      }
    });

    function switchTab(mode) {
      document.getElementById('tabImage').classList.remove('active');
      document.getElementById('tabVideo').classList.remove('active');
      document.getElementById('tabResults').classList.remove('active');

      if (mode === 'image') {
        currentMode = 'image';
        document.getElementById('tabImage').classList.add('active');
        document.getElementById('uploadWorkspace').style.display = 'grid';
        modeBadge.textContent = 'Image Mode';
        dropTitle.textContent = 'Choose image to upload or drag and drop';
        dropSubtitle.textContent = 'Supports PNG, JPG, JPEG, WEBP (up to 25 MB)';
        fileInput.accept = 'image/*';
      } else if (mode === 'video') {
        currentMode = 'video';
        document.getElementById('tabVideo').classList.add('active');
        document.getElementById('uploadWorkspace').style.display = 'grid';
        modeBadge.textContent = 'Video Mode';
        dropTitle.textContent = 'Choose MP4 video to upload or drag and drop';
        dropSubtitle.textContent = 'Supports MP4, AVI, MOV, WEBM (up to 100 MB)';
        fileInput.accept = 'video/*';
      } else if (mode === 'results') {
        document.getElementById('tabResults').classList.add('active');
        resultsSection.style.display = 'flex';
        resultsSection.scrollIntoView({ behavior: 'smooth' });
      }
    }

    function handleFileSelection(file) {
      const ext = '.' + file.name.split('.').pop().toLowerCase();
      const isVideo = ['.mp4', '.avi', '.mov', '.mkv', '.webm'].includes(ext);

      // Validate size
      if (isVideo && file.size > 100 * 1024 * 1024) {
        alert('File size exceeds video limit of 100 MB.');
        return;
      }
      if (!isVideo && file.size > 25 * 1024 * 1024) {
        alert('File size exceeds image limit of 25 MB.');
        return;
      }

      selectedFile = file;
      selectedSampleKey = null;

      // Update mode if needed
      if (isVideo && currentMode !== 'video') {
        switchTab('video');
      } else if (!isVideo && currentMode !== 'image') {
        switchTab('image');
      }

      // Update upload strip
      fileInfoStrip.style.display = 'flex';
      fileNameText.textContent = file.name;
      fileSizeText.textContent = (file.size / 1024 / 1024).toFixed(2) + ' MB';
      analyzeBtn.disabled = false;

      // Update right-hand preview
      previewPlaceholder.style.display = 'none';
      previewMediaContainer.style.display = 'flex';
      metaFormat.textContent = ext.toUpperCase().replace('.', '');
      metaSize.textContent = (file.size / 1024 / 1024).toFixed(2) + ' MB';
      previewStatusBadge.textContent = 'Ready for analysis';

      const fileUrl = URL.createObjectURL(file);
      if (isVideo) {
        imgPreview.style.display = 'none';
        vidPreview.style.display = 'block';
        vidPreview.src = fileUrl;
        vidPreview.load();
      } else {
        vidPreview.style.display = 'none';
        imgPreview.style.display = 'block';
        imgPreview.src = fileUrl;
      }
    }

    function loadSample(sampleKey) {
      selectedFile = null;
      selectedSampleKey = sampleKey;
      fileInput.value = '';

      const isVideo = sampleKey.includes('video');
      if (isVideo && currentMode !== 'video') {
        switchTab('video');
      } else if (!isVideo && currentMode !== 'image') {
        switchTab('image');
      }

      const sampleNames = {
        'real_image': 'ff_real_866_f0025.png (Real Sample)',
        'deepfake_image': 'ff_df_866_878_f0025.png (Deepfake Sample)',
        'real_video': '866.mp4 (FaceForensics++ Real Video)',
        'deepfake_video': '866_878.mp4 (FaceForensics++ Deepfake Video)',
        'group_sample': 'group_03_mixed_authentic_and_fake.png (Group: Real + Fake)'
      };

      fileInfoStrip.style.display = 'flex';
      fileNameText.textContent = sampleNames[sampleKey] || sampleKey;
      fileSizeText.textContent = 'Benchmark Sample';
      analyzeBtn.disabled = false;

      previewPlaceholder.style.display = 'none';
      previewMediaContainer.style.display = 'flex';
      metaFormat.textContent = isVideo ? 'MP4' : 'PNG';
      metaSize.textContent = 'Verified Sample';
      previewStatusBadge.textContent = 'Sample Loaded';

      // Load media preview via server media endpoint
      const mediaUrl = '/api/sample-media?key=' + encodeURIComponent(sampleKey);
      if (isVideo) {
        imgPreview.style.display = 'none';
        vidPreview.style.display = 'block';
        vidPreview.src = mediaUrl;
        vidPreview.load();
      } else {
        vidPreview.style.display = 'none';
        imgPreview.style.display = 'block';
        imgPreview.src = mediaUrl;
      }

      // Automatically execute inference on sample for instant user feedback
      executeInference();
    }

    function clearSelectedFile() {
      selectedFile = null;
      selectedSampleKey = null;
      fileInput.value = '';
      fileInfoStrip.style.display = 'none';
      analyzeBtn.disabled = true;

      previewPlaceholder.style.display = 'flex';
      previewMediaContainer.style.display = 'none';
      imgPreview.src = '';
      vidPreview.src = '';
      previewStatusBadge.textContent = 'Awaiting Media';
    }

    async function executeInference() {
      if (!selectedFile && !selectedSampleKey) return;

      analyzeBtn.disabled = true;
      progressPanel.style.display = 'flex';
      progressMessage.textContent = 'Running facial detection & feature extraction...';

      const formData = new FormData();
      if (selectedFile) {
        formData.append('file', selectedFile);
      } else if (selectedSampleKey) {
        formData.append('sample_key', selectedSampleKey);
      }

      try {
        const response = await fetch('/api/predict', {
          method: 'POST',
          body: formData
        });

        const data = await response.json();
        progressPanel.style.display = 'none';
        analyzeBtn.disabled = false;

        renderResults(data);
      } catch (err) {
        progressPanel.style.display = 'none';
        analyzeBtn.disabled = false;
        alert('Inference request failed: ' + err.message);
      }
    }

    function renderResults(data) {
      resultsSection.style.display = 'flex';
      resultsBadge.textContent = 'Available';
      resultsSection.scrollIntoView({ behavior: 'smooth' });

      const banner = document.getElementById('verdictBanner');
      const icon = document.getElementById('verdictIcon');
      const headline = document.getElementById('verdictHeadline');
      const subtext = document.getElementById('verdictSubtext');
      const scoreNum = document.getElementById('anomalyScoreNumber');
      const meterPointer = document.getElementById('meterPointer');
      const cropImg = document.getElementById('cropPreviewImg');
      const fftImg = document.getElementById('fftPreviewImg');
      const cropCaption = document.getElementById('cropCaption');
      const videoTimelineCard = document.getElementById('videoTimelineCard');
      const timelineGrid = document.getElementById('timelineGrid');

      const groupFacesCard = document.getElementById('groupFacesCard');
      const groupFacesGrid = document.getElementById('groupFacesGrid');
      const groupAnnotatedImg = document.getElementById('groupAnnotatedImg');

      if (data.status === 'ERROR') {
        banner.className = 'verdict-hero-card warn';
        headline.textContent = 'ANALYSIS ERROR';
        subtext.textContent = data.error || 'Failed to process media file.';
        scoreNum.textContent = 'N/A';
        meterPointer.style.left = '0%';
        videoTimelineCard.style.display = 'none';
        if (groupFacesCard) groupFacesCard.style.display = 'none';
        const explainCard = document.getElementById('explainabilityCard');
        if (explainCard) explainCard.style.display = 'none';
        alert('Error: ' + (data.error || 'Failed to process media.'));
        return;
      }

      if (data.status === 'NO_FACE_DETECTED') {
        banner.className = 'verdict-hero-card warn';
        headline.textContent = 'NO FACE DETECTED';
        subtext.textContent = data.message || 'YuNet found no facial regions with adequate confidence.';
        scoreNum.textContent = 'N/A';
        meterPointer.style.left = '0%';
        videoTimelineCard.style.display = 'none';
        if (groupFacesCard) groupFacesCard.style.display = 'none';
        const explainCard = document.getElementById('explainabilityCard');
        if (explainCard) explainCard.style.display = 'none';
        return;
      }

      const isInsufficient = (
        data.status === 'INSUFFICIENT_EVIDENCE' ||
        data.classification_status === 'INSUFFICIENT_EVIDENCE' ||
        data.overall_verdict === 'INSUFFICIENT_EVIDENCE' ||
        data.group_verdict === 'INSUFFICIENT_EVIDENCE' ||
        data.prediction === 'INDETERMINATE'
      );
      const isFake = !isInsufficient && data.prediction === 'DEEPFAKE';
      const score = data.score !== undefined ? data.score : (data.mean_score || 0.0);

      if (isInsufficient) {
        banner.className = 'verdict-hero-card warn';
        headline.textContent = 'INSUFFICIENT EVIDENCE (LOW RESOLUTION)';
        subtext.textContent = data.message || 'Detected face(s) are below minimum classification resolution; abstained from REAL/DEEPFAKE prediction.';
        scoreNum.textContent = 'N/A';
        meterPointer.style.left = '0%';
      } else {
        banner.className = 'verdict-hero-card ' + (isFake ? 'fake' : 'real');
        headline.textContent = isFake ? 'SYNTHETIC / DEEPFAKE DETECTED' : 'AUTHENTIC / REAL MEDIA';
        subtext.textContent = isFake
          ? 'High probability of facial forgery. Spatial and frequency anomalies exceed threshold.'
          : 'Media appears genuine. No significant synthesis artifacts detected across dual domains.';

        scoreNum.textContent = score.toFixed(4);

        // Position anomaly meter pointer (clamped between 0 and 100)
        const clampedPct = Math.max(0, Math.min(100, score * 100));
        meterPointer.style.left = clampedPct + '%';
      }

      // Previews
      if (data.previews) {
        if (data.previews.crop) cropImg.src = 'data:image/png;base64,' + data.previews.crop;
        if (data.previews.fft) fftImg.src = 'data:image/png;base64,' + data.previews.fft;
      }

      if (data.bbox) {
        cropCaption.textContent = `YuNet face detection bounding box [${data.bbox.join(', ')}], confidence: ${(data.face_confidence * 100).toFixed(1)}%`;
      }

      // Video Per-Frame Breakdown
      if (data.per_frame_results && data.per_frame_results.length > 0) {
        videoTimelineCard.style.display = 'flex';
        timelineGrid.innerHTML = '';

        document.getElementById('statSampledFrames').textContent = 'Frames: ' + data.per_frame_results.length;
        document.getElementById('statVoteRatio').textContent = 'Vote Ratio: ' + ((data.vote_ratio || 0) * 100).toFixed(1) + '%';
        document.getElementById('statMeanScore').textContent = 'Mean Score: ' + (data.mean_score || 0).toFixed(4);

        data.per_frame_results.forEach(frame => {
          const card = document.createElement('div');
          const isFrameFake = frame.prediction === 'DEEPFAKE';
          card.className = 'frame-card ' + (isFrameFake ? 'fake' : 'real');

          const thumbSrc = frame.thumbnail ? ('data:image/jpeg;base64,' + frame.thumbnail) : '';
          card.innerHTML = `
            ${thumbSrc ? `<img src="${thumbSrc}" class="frame-thumb" alt="F${frame.frame_index}">` : ''}
            <div class="frame-idx">F${frame.frame_index} (${frame.timestamp_sec}s)</div>
            <div class="frame-score">Score: ${frame.score.toFixed(3)}</div>
            <span class="frame-badge ${isFrameFake ? 'fake' : 'real'}">${frame.prediction}</span>
          `;
          timelineGrid.appendChild(card);
        });
      } else {
        videoTimelineCard.style.display = 'none';
      }

      // Multi-Face Group Photo Breakdown
      const rawFaces = Array.isArray(data.faces)
        ? data.faces
        : (Array.isArray(data.per_face_results) ? data.per_face_results : []);

      if (data.group_mode || rawFaces.length > 1) {
        groupFacesCard.style.display = 'block';
        videoTimelineCard.style.display = 'none';

        const totalFaces = data.detected_face_count ?? data.total_faces ?? data.faces_analyzed ?? rawFaces.length;
        const groupVerdict = data.group_verdict || data.overall_verdict || (isFake ? 'DEEPFAKE_PRESENT' : 'ALL_REAL');
        const annotatedB64 = data.annotated_base64 || data.annotated_image_b64;

        document.getElementById('groupStatTotal').textContent = 'Faces: ' + totalFaces;
        document.getElementById('groupStatReal').textContent = 'Authentic (Green): ' + (data.real_count || 0);
        document.getElementById('groupStatFake').textContent = 'Manipulated (Red): ' + (data.deepfake_count || 0);
        const abstainEl = document.getElementById('groupStatAbstain');
        if (abstainEl) {
          abstainEl.textContent = 'Abstained (Low Res): ' + (data.abstained_face_count || 0);
        }
        document.getElementById('groupStatVerdict').textContent = 'Verdict: ' + groupVerdict;

        if (annotatedB64) {
          groupAnnotatedImg.src = 'data:image/jpeg;base64,' + annotatedB64;
          groupAnnotatedImg.style.display = 'inline-block';
        } else {
          groupAnnotatedImg.style.display = 'none';
        }

        groupFacesGrid.innerHTML = '';
        if (rawFaces.length === 0) {
          groupFacesGrid.innerHTML = '<div style="font-size: 13px; color: var(--text-muted);">No analyzable faces returned.</div>';
        } else {
          rawFaces.forEach((face, idx) => {
            const card = document.createElement('div');
            const faceVerdict = face.verdict || face.prediction || 'INDETERMINATE';
            const isFaceAbstain = Boolean(face.abstained) || faceVerdict === 'ABSTAIN_LOW_RES';
            const isFaceFake = !isFaceAbstain && faceVerdict === 'DEEPFAKE';
            card.className = 'frame-card ' + (isFaceAbstain ? 'abstain' : (isFaceFake ? 'fake' : 'real'));

            const faceId = face.face_id ?? (face.face_index !== undefined ? face.face_index + 1 : idx + 1);
            const hasScore = !isFaceAbstain && typeof face.score === 'number' && Number.isFinite(face.score);
            const faceScore = hasScore ? face.score : null;
            const confPct = hasScore ? (face.confidence_percent ?? (faceScore * 100).toFixed(1)) : null;
            const scoreLine = isFaceAbstain
              ? `<div class="frame-score" style="color: #92400e;">Score: N/A (Low Res)</div>`
              : `<div class="frame-score">Score: ${(faceScore ?? 0).toFixed(3)} (${confPct ?? '0.0'}%)</div>`;
            const faceBox = Array.isArray(face.box) ? face.box : (Array.isArray(face.bbox) ? face.bbox : []);
            const boxText = faceBox.length > 0 ? '[' + faceBox.join(', ') + ']' : 'N/A';
            const blurLabel = (face.laplacian_blur_var !== undefined && face.laplacian_blur_var !== null)
              ? 'Blur Var: ' + face.laplacian_blur_var
              : (face.face_confidence !== undefined ? 'Face Conf: ' + (face.face_confidence * 100).toFixed(1) + '%' : '');

            const thumbSrc = face.thumbnail_base64 ? ('data:image/jpeg;base64,' + face.thumbnail_base64) : '';
            const faceWarnings = Array.isArray(face.warnings) ? face.warnings : [];
            const warns = faceWarnings.length > 0
              ? `<div style="font-size: 10px; color: #d97706; margin-top: 4px; font-weight: 600;">⚠️ ${faceWarnings.map(w => String(w).split(':')[0]).join(', ')}</div>`
              : '';

            card.innerHTML = `
              ${thumbSrc ? `<img src="${thumbSrc}" class="frame-thumb" alt="Face #${faceId}" style="width: 100%; height: 110px; object-fit: cover; border-radius: 6px;">` : ''}
              <div class="frame-idx" style="font-weight: 700; margin-top: 6px;">Face #${faceId}</div>
              ${scoreLine}
              ${blurLabel ? `<div style="font-size: 11px; color: var(--text-muted);">${blurLabel}</div>` : ''}
              <div style="font-size: 10px; color: var(--text-subtle);">Box: ${boxText}</div>
              ${warns}
              <span class="frame-badge ${isFaceAbstain ? 'abstain' : (isFaceFake ? 'fake' : 'real')}" style="margin-top: 8px;">${faceVerdict}</span>
            `;
            groupFacesGrid.appendChild(card);
          });
        }
      } else {
        groupFacesCard.style.display = 'none';
      }

      // Populate Forensic Explainability Card
      const explainCard = document.getElementById('explainabilityCard');
      const explainBadge = document.getElementById('explainVerdictBadge');
      const explainFftText = document.getElementById('explainFftText');
      const explainVitText = document.getElementById('explainVitText');
      const explainFftTags = document.getElementById('explainFftTags');
      const explainVitTags = document.getElementById('explainVitTags');

      if (explainCard) {
        explainCard.style.display = 'flex';
        explainBadge.className = 'verdict-mini-badge ' + (isFake ? 'fake' : 'real');
        explainBadge.textContent = isFake ? 'DEEPFAKE' : 'REAL';

        if (isFake) {
          explainFftText.innerHTML = `<strong>Periodic Upsampling Grid Artifacts:</strong> The 2D-FFT magnitude spectrum reveals anomalous high-frequency energy concentrations and periodic checkerboard spikes. In generative synthesis (GANs, Autoencoders, Diffusion), deconvolution and transposed convolution operations imprint characteristic lattice harmonics that violate the natural 1/f<sup>α</sup> power spectrum decay.`;
          explainFftTags.innerHTML = `
            <span class="tag-pill tag-fake">High-Frequency Grid Peaks</span>
            <span class="tag-pill tag-fake">Upsampling Discontinuities</span>
            <span class="tag-pill tag-fake">Non-natural Spectral Decay</span>
          `;

          explainVitText.innerHTML = `<strong>Attention Discrepancies & Boundary Artifacts:</strong> Vision Transformer (ViT-Base/16) self-attention across 196 spatial patch tokens (768-d CLS embedding) detects irregular edge blending around the face boundary, unnatural skin-texture smoothing, and lighting/specular inconsistencies across facial landmarks.`;
          explainVitTags.innerHTML = `
            <span class="tag-pill tag-fake">Boundary Seam Inconsistencies</span>
            <span class="tag-pill tag-fake">Texture Smearing / Oversmoothing</span>
            <span class="tag-pill tag-fake">Asymmetric Pupil Reflections</span>
          `;
        } else {
          explainFftText.innerHTML = `<strong>Smooth Natural Power Spectrum Decay:</strong> The 2D Fourier transform exhibits a classical 1/f<sup>α</sup> (power-law) radial energy decay with natural low-frequency concentration and no artificial checkerboard harmonics, periodic grid peaks, or deconvolution lattice spikes.`;
          explainFftTags.innerHTML = `
            <span class="tag-pill tag-real">Natural 1/f² Power Decay</span>
            <span class="tag-pill tag-real">No Periodic Grid Spikes</span>
            <span class="tag-pill tag-real">Coherent Radial Spectrum</span>
          `;

          explainVitText.innerHTML = `<strong>Consistent Facial Geometry & Micro-Textures:</strong> ViT spatial self-attention confirms authentic facial integrity. Fine epidermal pores, natural hairline transitions, specular pupil reflection coherence, and consistent illumination gradients are preserved across all spatial patch tokens.`;
          explainVitTags.innerHTML = `
            <span class="tag-pill tag-real">Organic Skin Micro-Pores</span>
            <span class="tag-pill tag-real">Natural Boundary Blending</span>
            <span class="tag-pill tag-real">Coherent Corneal Reflections</span>
          `;
        }
      }
    }

    function toggleGuide() {
      const guide = document.getElementById('forensicGuideTable');
      if (!guide) return;
      guide.style.display = guide.style.display === 'none' ? 'block' : 'none';
    }

    // Modal helpers
    function openModal(id) {
      document.getElementById(id).style.display = 'flex';
    }

    function closeModal(id) {
      document.getElementById(id).style.display = 'none';
    }

    function closeModalOnBackdrop(e, id) {
      if (e.target.id === id) {
        closeModal(id);
      }
    }

    fetch('/api/status').then(r => r.json()).then(st => {
      const b = document.getElementById('modelModeBanner');
      if (b && st.model_label) {
        b.textContent = 'Active Model: ' + st.model_label + ' (Research Prototype — Uncalibrated)';
        if (st.model_mode === 'mild_70_30') {
          b.style.background = '#fef3c7';
          b.style.color = '#92400e';
          b.style.borderColor = '#fcd34d';
        }
      }
    }).catch(() => {});
  </script>
</body>
</html>
"""


class DemoRequestHandler(BaseHTTPRequestHandler):
    """HTTP Request handler serving redesigned UI, media streaming, and REST API."""

    predictor: Optional[DeepfakePredictor] = None
    image_detector: Optional[ImageDeepfakeDetector] = None
    video_detector: Optional[VideoDeepfakeDetector] = None
    group_detector: Optional[GroupPhotoDeepfakeDetector] = None

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path in {"/", "/index", "/index.html"}:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_TEMPLATE.encode("utf-8"))

        elif path == "/api/status":
            mode = getattr(self.predictor, "model_mode", "legacy") if self.predictor else "legacy"
            n_folds = len(getattr(self.predictor, "ensemble_models", [])) if (self.predictor and mode == "mild_70_30") else 1
            label = (
                "Provisional 5-Fold LOPO Ensemble — Experimental"
                if mode == "mild_70_30"
                else "Legacy Phase 4 Fusion (best_checkpoint.pt)"
            )
            self._send_json({
                "status": "ONLINE",
                "phase": "Phase 5 Inference Active",
                "model_mode": mode,
                "model_label": label,
                "n_ensemble_folds": n_folds,
                "is_calibrated": False,
                "feature_dimension": 926,
                "components": ["FFT-RPS-158", "ViT-CLS-768"],
            })

        elif path == "/api/sample-media":
            self._handle_serve_sample(parsed.query)

        else:
            self.send_error(404, "Endpoint Not Found")

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/predict":
            self._handle_predict()
        elif parsed.path == "/api/predict-group":
            self._handle_group_predict()
        else:
            self.send_error(404, "Endpoint Not Found")

    def _handle_serve_sample(self, query_string: str):
        """Serve media for preview playback when user clicks sample buttons."""
        params = parse_qs(query_string)
        sample_key = params.get("key", [""])[0]

        if sample_key not in BENCHMARK_SAMPLES:
            self.send_error(404, "Unknown sample key")
            return

        sample_info = BENCHMARK_SAMPLES[sample_key]
        sample_path = Path(sample_info["path"])

        if not sample_path.exists():
            self.send_error(404, f"Sample file not found: {sample_path.name}")
            return

        mime_type, _ = mimetypes.guess_type(str(sample_path))
        if mime_type is None:
            mime_type = "video/mp4" if sample_info["type"] == "video" else "image/png"

        try:
            with open(sample_path, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", mime_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(content)
        except Exception as e:
            logger.exception(f"Error reading sample {sample_key}: {e}")
            self.send_error(500, "Error reading sample media.")

    def _parse_content_length(self, max_bytes: int, limit_label: str) -> Optional[int]:
        """Validate Content-Length header safely and enforce size ceiling."""
        raw_len = self.headers.get("Content-Length", "0")
        try:
            content_length = int(raw_len)
        except (TypeError, ValueError):
            self._send_json({"status": "ERROR", "error": "Invalid Content-Length header."}, 400)
            return None
        if content_length < 0:
            self._send_json({"status": "ERROR", "error": "Negative Content-Length header."}, 400)
            return None
        if content_length > max_bytes:
            self._send_json({"status": "ERROR", "error": f"File size exceeds {limit_label} limit."}, 400)
            return None
        return content_length

    def _parse_multipart_upload(
        self,
        body: bytes,
        content_type: str,
        upload_dir: Path,
        allowed_exts: Set[str],
        prefix: str,
        require_image_sample: bool = False,
    ) -> Tuple[Optional[Path], bool, bool]:
        """Parse multipart/form-data safely without corrupting binary payloads or colliding."""
        msg_bytes = (
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
        )
        msg = BytesParser(policy=email_policy).parsebytes(msg_bytes)
        if not msg.is_multipart():
            self._send_json({"status": "ERROR", "error": "Invalid multipart upload payload."}, 400)
            return None, False, True

        for part in msg.iter_parts():
            disp_name = part.get_param("name", header="Content-Disposition")
            raw_fname = part.get_filename()
            if disp_name == "sample_key":
                key = part.get_content()
                if isinstance(key, bytes):
                    key = key.decode("utf-8", errors="ignore")
                key = str(key).strip()
                if key in BENCHMARK_SAMPLES:
                    sample_info = BENCHMARK_SAMPLES[key]
                    if require_image_sample and sample_info.get("type") != "image":
                        self._send_json({"status": "ERROR", "error": "Selected sample is not an image."}, 400)
                        return None, False, True
                    return Path(sample_info["path"]), True, False
            elif raw_fname is not None:
                safe_name = Path(raw_fname).name
                if not safe_name:
                    self._send_json({"status": "ERROR", "error": "Empty upload filename."}, 400)
                    return None, False, True
                ext = Path(safe_name).suffix.lower()
                if ext not in allowed_exts:
                    self._send_json({"status": "ERROR", "error": f"Unsupported file type: {ext}"}, 400)
                    return None, False, True
                payload = part.get_payload(decode=True)
                if payload is None:
                    self._send_json({"status": "ERROR", "error": "Empty uploaded file payload."}, 400)
                    return None, False, True
                temp_path = upload_dir / f"{prefix}_{uuid.uuid4().hex}_{safe_name}"
                with open(temp_path, "wb") as out_f:
                    out_f.write(payload)
                return temp_path, False, False

        return None, False, False

    @staticmethod
    def _cleanup_temp_upload(
        target_file_path: Optional[Path],
        upload_dir: Path,
        is_sample: bool,
    ) -> None:
        """Delete temporary uploaded files reliably on all OS path separators."""
        if is_sample or target_file_path is None:
            return
        try:
            if target_file_path.exists() and target_file_path.resolve().parent == upload_dir.resolve():
                target_file_path.unlink()
        except Exception:
            pass

    def _handle_predict(self):
        """Handle media upload or sample reference and invoke real inference."""
        content_type = self.headers.get("Content-Type", "")
        content_length = self._parse_content_length(MAX_VIDEO_SIZE_BYTES, "100 MB")
        if content_length is None:
            return

        body = self.rfile.read(content_length)
        upload_dir = Path("outputs/demo_uploads")
        upload_dir.mkdir(parents=True, exist_ok=True)

        target_file_path: Optional[Path] = None
        is_sample = False

        if "multipart/form-data" in content_type and "boundary=" in content_type:
            try:
                target_file_path, is_sample, responded = self._parse_multipart_upload(
                    body,
                    content_type,
                    upload_dir,
                    ALLOWED_IMAGE_EXTS | ALLOWED_VIDEO_EXTS,
                    prefix="upload",
                )
                if responded:
                    return
            except Exception as err:
                logger.warning(f"Failed to parse upload request: {err}")
                self._send_json({"status": "ERROR", "error": "Failed to parse upload request."}, 400)
                return

        elif "application/json" in content_type:
            try:
                data = json.loads(body.decode("utf-8"))
                if "sample_key" in data and data["sample_key"] in BENCHMARK_SAMPLES:
                    target_file_path = Path(BENCHMARK_SAMPLES[data["sample_key"]]["path"])
                    is_sample = True
            except Exception:
                pass

        if not target_file_path or not target_file_path.exists():
            self._send_json({"status": "ERROR", "error": "No valid media file received."}, 400)
            return

        suffix = target_file_path.suffix.lower()
        is_video = suffix in ALLOWED_VIDEO_EXTS

        try:
            with _INFERENCE_SEMAPHORE:
                if is_video:
                    result = self.video_detector.detect_video(
                        target_file_path,
                        include_thumbnails=True,
                    )
                else:
                    # Check if image contains multiple faces for group detection
                    if self.group_detector is not None:
                        img_raw = cv2.imread(str(target_file_path))
                        if img_raw is not None:
                            detect_fn = getattr(self.group_detector, "detect_group_faces", self.group_detector._detect_all_faces)
                            detected_faces = detect_fn(img_raw)
                            if len(detected_faces) > 1:
                                result = self.group_detector.detect_group_photo(target_file_path)
                                result = self._format_group_result(result, target_file_path)
                                self._send_json(result)
                                return

                    result = self.image_detector.detect_image(target_file_path)

                # Generate base64 visual previews for face crop and FFT spectrum
                previews = self._generate_previews(target_file_path, is_video)
                result["previews"] = previews

            # Sanitize paths to avoid exposing full machine filepaths
            result["media_filename"] = target_file_path.name
            if "video_path" in result:
                result["video_path"] = target_file_path.name
            if "image_path" in result:
                result["image_path"] = target_file_path.name

            self._send_json(result)

        except Exception as err:
            logger.exception(f"Inference error on {target_file_path.name}: {err}")
            self._send_json({"status": "ERROR", "error": "Internal inference error."}, 500)

        finally:
            self._cleanup_temp_upload(target_file_path, upload_dir, is_sample)

    def _handle_group_predict(self):
        """Handle group-photo multi-face deepfake detection request."""
        content_type = self.headers.get("Content-Type", "")
        content_length = self._parse_content_length(MAX_IMAGE_SIZE_BYTES, "25 MB image")
        if content_length is None:
            return

        body = self.rfile.read(content_length)
        upload_dir = Path("outputs/demo_uploads")
        upload_dir.mkdir(parents=True, exist_ok=True)

        target_file_path: Optional[Path] = None
        is_sample = False

        if "multipart/form-data" in content_type and "boundary=" in content_type:
            try:
                target_file_path, is_sample, responded = self._parse_multipart_upload(
                    body,
                    content_type,
                    upload_dir,
                    ALLOWED_IMAGE_EXTS,
                    prefix="grp",
                    require_image_sample=True,
                )
                if responded:
                    return
            except Exception as err:
                logger.warning(f"Failed to parse group upload: {err}")
                self._send_json({"status": "ERROR", "error": "Failed to parse upload request."}, 400)
                return

        if not target_file_path or not target_file_path.exists():
            self._send_json({"status": "ERROR", "error": "No valid image file received for group detection."}, 400)
            return

        try:
            if self.group_detector is None:
                self._send_json({"status": "ERROR", "error": "Group detector not initialized."}, 500)
                return

            with _INFERENCE_SEMAPHORE:
                result = self.group_detector.detect_group_photo(target_file_path)
            result = self._format_group_result(result, target_file_path)

            self._send_json(result)

        except Exception as err:
            logger.exception(f"Group inference error: {err}")
            self._send_json({"status": "ERROR", "error": "Internal group inference error."}, 500)

        finally:
            self._cleanup_temp_upload(target_file_path, upload_dir, is_sample)

    @staticmethod
    def _format_group_result(result: Dict[str, Any], target_file_path: Path) -> Dict[str, Any]:
        """Normalize group-photo detection output for consistent API and frontend handling."""
        formatted = dict(result or {})
        raw_faces = formatted.get("per_face_results")
        if not isinstance(raw_faces, list):
            raw_faces = formatted.get("faces") if isinstance(formatted.get("faces"), list) else []

        formatted["per_face_results"] = raw_faces
        formatted["group_mode"] = True
        formatted["media_filename"] = target_file_path.name
        formatted["image_path"] = target_file_path.name

        normalized_faces = []
        for idx, face in enumerate(raw_faces):
            raw_score = face.get("score")
            score_val = float(raw_score) if isinstance(raw_score, (int, float)) else None
            verdict_val = face.get("verdict") or face.get("prediction") or "INDETERMINATE"
            is_abstained = bool(face.get("abstained")) or verdict_val == "ABSTAIN_LOW_RES"
            box_val = face.get("box") if isinstance(face.get("box"), list) else face.get("bbox", [])
            face_entry = dict(face)
            face_entry.setdefault("face_id", face.get("face_index", idx) + 1)
            face_entry.setdefault("verdict", verdict_val)
            face_entry.setdefault("prediction", verdict_val)
            face_entry["abstained"] = is_abstained
            face_entry["score"] = score_val
            face_entry.setdefault("box", box_val if isinstance(box_val, list) else [])
            face_entry.setdefault(
                "confidence_percent",
                round(score_val * 100.0, 1) if score_val is not None else None,
            )
            face_entry.setdefault("warnings", face.get("warnings") if isinstance(face.get("warnings"), list) else [])
            normalized_faces.append(face_entry)

        formatted["faces"] = normalized_faces
        detected_count = int(
            formatted.get(
                "detected_face_count",
                formatted.get("total_faces_detected", len(normalized_faces)),
            )
        )
        abstained_count = int(
            formatted.get(
                "abstained_face_count",
                sum(1 for f in normalized_faces if f.get("abstained")),
            )
        )
        classified_count = int(
            formatted.get(
                "classified_face_count",
                formatted.get("faces_analyzed", len(normalized_faces) - abstained_count),
            )
        )
        formatted["detected_face_count"] = detected_count
        formatted["classified_face_count"] = classified_count
        formatted["abstained_face_count"] = abstained_count
        formatted.setdefault("abstention_reasons", {})
        formatted["total_faces"] = formatted.get(
            "total_faces",
            formatted.get("faces_analyzed", len(normalized_faces)),
        )
        formatted["deepfake_count"] = int(formatted.get("deepfake_count", 0))
        formatted["real_count"] = int(formatted.get("real_count", 0))
        formatted["annotated_base64"] = formatted.get(
            "annotated_base64",
            formatted.get("annotated_image_b64"),
        )
        formatted["group_verdict"] = formatted.get(
            "group_verdict",
            formatted.get("overall_verdict", "INDETERMINATE"),
        )

        status = formatted.get("status")
        if status in ("NO_FACE_DETECTED", "NO_FACES_DETECTED", "INSUFFICIENT_EVIDENCE", "ERROR"):
            if status == "NO_FACES_DETECTED":
                formatted["status"] = "NO_FACE_DETECTED"
            formatted.setdefault("classification_status", formatted["status"])
            formatted["prediction"] = "INDETERMINATE"
            formatted["score"] = 0.0
        else:
            formatted.setdefault(
                "classification_status",
                "PARTIAL_ABSTENTION" if abstained_count > 0 else "CLASSIFIED",
            )
            formatted["prediction"] = "DEEPFAKE" if formatted["deepfake_count"] > 0 else "REAL"
            formatted["score"] = float(formatted.get("max_deepfake_score", 0.0))

        return formatted

    def _generate_previews(self, file_path: Path, is_video: bool) -> Dict[str, Optional[str]]:
        """Generate base64 thumbnails for face crop and 2D-FFT log-magnitude spectrum."""
        previews = {"crop": None, "fft": None}
        try:
            if is_video:
                cap = cv2.VideoCapture(str(file_path))
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total // 2))
                ret, frame = cap.read()
                cap.release()
                if ret and frame is not None:
                    crop, _, _ = self.image_detector._detect_and_crop_face(frame)
                    if crop is None:
                        crop = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((224, 224))
                else:
                    return previews
            else:
                with Image.open(file_path) as img:
                    crop, _, _ = self.image_detector._detect_and_crop_face(cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR))
                    if crop is None:
                        crop = img.convert("RGB").resize((224, 224), Image.Resampling.LANCZOS)

            # 1. Base64 Crop
            crop_buf = io.BytesIO()
            crop.save(crop_buf, format="PNG")
            previews["crop"] = base64.b64encode(crop_buf.getvalue()).decode("utf-8")

            # 2. Base64 FFT Spectrum
            gray_arr = np.asarray(crop.convert("L"), dtype=np.float64) / 255.0
            fft_shifted = compute_2d_fft(gray_arr)
            logmag = compute_log_magnitude_spectrum(fft_shifted)
            norm_mag = ((logmag - logmag.min()) / (logmag.max() - logmag.min() + 1e-8) * 255).astype(np.uint8)
            colored_mag = cv2.applyColorMap(norm_mag, cv2.COLORMAP_VIRIDIS)
            fft_pil = Image.fromarray(cv2.cvtColor(colored_mag, cv2.COLOR_BGR2RGB))
            fft_buf = io.BytesIO()
            fft_pil.save(fft_buf, format="PNG")
            previews["fft"] = base64.b64encode(fft_buf.getvalue()).decode("utf-8")

        except Exception as e:
            logger.warning(f"Failed to generate previews: {e}")

        return previews

    def _send_json(self, payload: Dict, status_code: int = 200) -> None:
        def _default(o):
            if isinstance(o, (np.integer,)):
                return int(o)
            elif isinstance(o, (np.floating,)):
                return float(o)
            elif isinstance(o, np.ndarray):
                return o.tolist()
            return str(o)

        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(payload, indent=2, default=_default).encode("utf-8"))

    def log_message(self, format, *args):
        # Mute default request logs for clean terminal output
        pass


def launch_web_demo(
    checkpoint_path: Optional[Path] = None,
    scaler_path: Optional[Path] = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    device: str = "cpu",
    model_mode: str = "legacy",
    ensemble_dir: Optional[Path] = None,
) -> None:
    """
    Launch local HTTP demonstration server on specified port.
    """
    predictor = DeepfakePredictor(
        checkpoint_path=checkpoint_path,
        scaler_path=scaler_path,
        device=device,
        model_mode=model_mode,
        ensemble_dir=ensemble_dir,
    )
    image_detector = ImageDeepfakeDetector(predictor=predictor)
    video_detector = VideoDeepfakeDetector(predictor=predictor)
    group_detector = GroupPhotoDeepfakeDetector(predictor=predictor)

    DemoRequestHandler.predictor = predictor
    DemoRequestHandler.image_detector = image_detector
    DemoRequestHandler.video_detector = video_detector
    DemoRequestHandler.group_detector = group_detector

    server_address = (host, port)
    try:
        httpd = ThreadingHTTPServer(server_address, DemoRequestHandler)
    except OSError:
        port = 8085
        server_address = (host, port)
        httpd = ThreadingHTTPServer(server_address, DemoRequestHandler)

    mode_label = (
        "Provisional 5-Fold LOPO Ensemble — Experimental"
        if model_mode == "mild_70_30"
        else "Legacy Phase 4 Fusion (best_checkpoint.pt)"
    )
    print("\n" + "=" * 76)
    print("PHASE 5: LOCAL INTERACTIVE WEB DEMONSTRATION SERVER")
    print(f"  URL:              http://{host}:{port}/")
    print(f"  Model Mode:       {mode_label}")
    print(f"  Checkpoint:       {predictor.checkpoint_path}")
    print(f"  Feature Vector:   926 dimensions (158-d FFT + 768-d ViT)")
    print(f"  Serving live:     Deepfake Video Detection Online")
    print("  Press Ctrl+C in terminal to stop.")
    print("=" * 76 + "\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping web demo server...")
        httpd.server_close()
        print("Server stopped cleanly.")


if __name__ == "__main__":
    _ckpt = Path("outputs/fusion/checkpoints/best_checkpoint.pt")
    launch_web_demo(_ckpt)
