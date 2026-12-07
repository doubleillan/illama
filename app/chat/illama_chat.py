from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from datetime import datetime, timezone
import json
import logging
import copy
import os
import base64
import mimetypes
import shutil
import socket
import subprocess
import tempfile
import threading
from contextlib import closing
import time
import hashlib
import urllib.error
import urllib.request
import uuid
import sys
import re
import math
import math_tools
from attachment_formats import parse_document
from csat_bundle import parse_bundle
from chat_generation import LIVE_INPUT_GUIDE, live_entries, GenerationStore, GenerationConflict, merge_messages as merge_generation_messages, thought_only

# API 연결·로컬 추론·생각 설정·속도 표시 모듈(api_providers.py 등)과 그 화면(web/api-settings.js 등)은 이 폴더에 있다.
SHARED_WEB_DIR = Path(__file__).resolve().parent / "web"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_providers import ProviderError, is_api_model
from illama_inference import LocalProviderManager as ProviderManager, BASE as LOCAL_API_BASE
from local_inference import LocalInferenceError
from unified_inference import UnifiedLocalInference as LocalInference, deepseek
from thinking_controls import selected_value, reasoning_effort
from unified_inference import UnifiedThinkingRegistry as ThinkingRegistry
from runtime_metrics import openai_metrics, generation_metrics, sanitize_generation_metrics

# 폰에서 접속할 Python 미니 웹 UI 포트
HOST = "0.0.0.0"
PORT = 8000

# 채팅 내역은 이 스크립트 옆의 폴더에 저장된다.
SCRIPT_DIR = Path(__file__).resolve().parent
MATH_WEB_DIR = SCRIPT_DIR / "math_web"
DATA_DIR = Path(os.environ.get("ILLAMA_CHAT_DATA") or SCRIPT_DIR.parents[2] / "LLM" / "ollama_mobile_data").resolve()
API_PROVIDERS = ProviderManager(DATA_DIR / "api-providers.json")
LOCAL_INFERENCE = None
LOCAL_INFERENCE_LOCK = threading.Lock()

# 채팅은 방별 파일로 분리하고, 목록용 메타데이터만 작은 인덱스에 저장한다.
# 기존 chats.json이 있으면 최초 실행 시 자동 마이그레이션한다.
CHATS_DIR = DATA_DIR / "chats"
CHAT_INDEX_PATH = DATA_DIR / "chats_index.json"
LEGACY_CHAT_STORE_PATH = DATA_DIR / "chats.json"
BACKUP_DIR = DATA_DIR / "backups"
ATTACHMENTS_DIR = DATA_DIR / "attachments"
MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024
STORE_LOCK = threading.RLock()
STORE_VERSION = 2
EXTERNAL_CHAT_OWNERS = {}

# 인터넷 검색은 Ollama Web Search API를 사용한다.
# 사용하려면 Windows 환경변수 OLLAMA_API_KEY에 API key를 넣어야 한다.
OLLAMA_WEB_SEARCH_URL = "https://ollama.com/api/web_search"


HTML = r"""
<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <meta id="themeColorMeta" name="theme-color" content="#111419">
  <title>illama</title>
  <link rel="stylesheet" href="/math-web/vendor/katex/katex.min.css">
  <link rel="stylesheet" href="/math-web/math-ui.css">
  <script defer src="/math-web/vendor/katex/katex.min.js"></script>
  <script defer src="/math-web/vendor/katex/contrib/auto-render.min.js"></script>
  <script defer src="/math-web/math-ui.js"></script>
  <link rel="stylesheet" href="/api-settings.css">
  <script src="/api-settings.js" defer></script>
  <link rel="stylesheet" href="/inference-network.css">
  <script src="/inference-network.js" defer></script>
  <link rel="stylesheet" href="/bounded-select.css">
  <script src="/bounded-select.js" defer></script>
  <script>
    try {
      const savedTheme = localStorage.getItem("ollama_mobile_ui_theme_v1");
      document.documentElement.dataset.theme = savedTheme === "light" ? "light" : "dark";
    } catch (e) {
      document.documentElement.dataset.theme = "dark";
    }
  </script>

  <style>
    :root {
      --bg: #0f1115;
      --panel: #171a21;
      --panel2: #1f2430;
      --text: #e8eaf0;
      --muted: #9aa3b2;
      --border: #2b3140;
      --accent: #7aa2ff;
      --danger: #ff7676;
      --user: #26324a;
      --assistant: #1b1f29;
      --thinking: #121722;
      --overlay: rgba(0, 0, 0, .58);
    }

    #model-settings-dialog { --line: var(--border); }
    #model-settings-dialog .model-settings-navigation { display:none; }
    #model-settings-dialog .connection-toolbar .field { display:flex; flex-direction:column; gap:8px; }
    #model-settings-dialog::backdrop { background: var(--overlay); }

    * {
      box-sizing: border-box;
    }

    html, body {
      margin: 0;
      padding: 0;
      width: 100%;
      min-height: 100%;
      background: var(--bg);
      color: var(--text);
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      -webkit-text-size-adjust: 100%;
      overscroll-behavior: none;
    }

    body {
      padding-top: env(safe-area-inset-top);
      padding-bottom: env(safe-area-inset-bottom);
    }

    .app {
      display: flex;
      flex-direction: column;
      height: 100dvh;
      max-width: 920px;
      margin: 0 auto;
      background: var(--bg);
    }

    .topbar {
      position: sticky;
      top: 0;
      z-index: 20;
      height: 58px;
      padding: 8px 10px;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      display: grid;
      grid-template-columns: 44px minmax(0, 1fr) auto auto auto;
      align-items: center;
      gap: 8px;
    }

    .icon-btn {
      width: 44px;
      min-width: 44px;
      height: 42px;
      padding: 0;
      border-radius: 12px;
      font-size: 22px;
      line-height: 1;
    }

    .topbar [data-inference-settings], .topbar .manager-link {
      white-space: nowrap;
      font-size: 12px;
      padding: 8px 10px;
      min-height: 36px;
    }

    .title-wrap {
      min-width: 0;
    }

    .title {
      font-size: 17px;
      font-weight: 800;
      line-height: 1.1;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .subtitle {
      margin-top: 3px;
      font-size: 12px;
      color: var(--muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .status {
      font-size: 12px;
      color: var(--muted);
      white-space: nowrap;
      padding-right: 2px;
      text-align: right;
    }

    .gpu-monitor {
      z-index: 19;
      display: none;
      flex-direction: column;
      gap: 3px;
      padding: 5px 10px 6px;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      color: var(--muted);
      font-size: 11.5px;
      line-height: 1.25;
      font-variant-numeric: tabular-nums;
    }

    .gpu-monitor.visible {
      display: flex;
    }

    .gpu-status-line {
      white-space: nowrap;
      overflow-x: auto;
      overflow-y: hidden;
      scrollbar-width: none;
    }

    .gpu-status-line::-webkit-scrollbar {
      display: none;
    }

    select, button, textarea, input {
      font: inherit;
    }

    select {
      min-width: 0;
      width: 100%;
      padding: 11px 12px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: var(--panel2);
      color: var(--text);
      font-size: 15px;
    }

    button {
      border: 1px solid var(--border);
      background: var(--panel2);
      color: var(--text);
      border-radius: 12px;
      padding: 11px 14px;
      font-size: 15px;
      font-weight: 700;
      min-height: 44px;
      touch-action: manipulation;
      user-select: none;
      -webkit-user-select: none;
    }

    button:active {
      transform: scale(0.98);
    }

    button.primary {
      background: var(--accent);
      color: #08111f;
      border: none;
    }

    button.danger {
      color: var(--danger);
    }

    button:disabled {
      opacity: 0.5;
    }

    .chat {
      flex: 1;
      overflow-y: auto;
      padding: 12px;
      padding-bottom: 16px;
      scroll-behavior: auto;
      -webkit-overflow-scrolling: touch;
    }

    .empty {
      margin: 20px 4px;
      padding: 16px;
      border: 1px dashed var(--border);
      border-radius: 14px;
      color: var(--muted);
      font-size: 14px;
      line-height: 1.5;
    }

    .msg {
      margin: 0 0 12px 0;
      padding: 12px 13px;
      border-radius: 14px;
      border: 1px solid var(--border);
      white-space: pre-wrap;
      word-break: break-word;
      overflow-wrap: anywhere;
      line-height: 1.55;
      font-size: 15.5px;
      user-select: text;
      -webkit-user-select: text;
    }

    .msg .role {
      display: block;
      font-size: 12px;
      font-weight: 800;
      color: var(--muted);
      margin-bottom: 6px;
      letter-spacing: .02em;
      user-select: none;
      -webkit-user-select: none;
    }

    .msg.user {
      background: var(--user);
      margin-left: 26px;
    }

    .msg.assistant {
      background: var(--assistant);
      margin-right: 26px;
    }

    .live-user-input { white-space:pre-wrap; margin-block:10px; }
    .msg.error {
      border-color: var(--danger);
      color: var(--danger);
      background: #1b1114;
    }

    .msg.editing-target {
      outline: 2px solid var(--accent);
    }

    .msg-actions {
      display: flex;
      gap: 6px;
      margin-top: 10px;
      padding-top: 8px;
      border-top: 1px solid var(--border);
      user-select: none;
      -webkit-user-select: none;
    }

    .msg-action-btn {
      min-height: 34px;
      padding: 7px 10px;
      border-radius: 10px;
      font-size: 13px;
      font-weight: 800;
      color: var(--muted);
      background: rgba(255, 255, 255, 0.03);
    }

    .msg-action-btn.primary-lite {
      color: var(--accent);
    }

    .message-metrics {
      margin-top: 10px;
      padding-top: 10px;
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 11.5px;
      line-height: 1.45;
      font-variant-numeric: tabular-nums;
      white-space: normal;
      overflow-wrap: anywhere;
    }

    .msg-action-btn.danger-lite {
      color: var(--danger);
    }

    .thinking-box, .search-box {
      margin: 0 0 10px 0;
      padding: 10px 11px;
      border-radius: 10px;
      background: var(--thinking);
      border: 1px dashed var(--border);
      color: var(--muted);
      font-size: 13px;
      line-height: 1.45;
      white-space: pre-wrap;
    }

    .search-box {
      white-space: normal;
    }

    details.thinking-details > summary,
    .search-box summary {
      cursor: pointer;
      color: var(--accent);
      font-weight: 800;
      font-size: 12px;
      margin-bottom: 4px;
      letter-spacing: .02em;
    }

    .search-item {
      margin-top: 7px;
      padding-top: 7px;
      border-top: 1px solid var(--border);
      word-break: break-word;
    }

    .search-item a {
      color: var(--accent);
      text-decoration: none;
    }

    .composer {
      padding: 10px 12px calc(10px + env(safe-area-inset-bottom));
      background: var(--panel);
      border-top: 1px solid var(--border);
      transition: border-color 0.12s ease, box-shadow 0.12s ease;
    }

    .composer.drag-over {
      border-top-color: var(--accent);
      box-shadow: inset 0 0 0 2px var(--accent);
    }

    .composer.drag-over textarea {
      border-color: var(--accent);
    }

    textarea {
      width: 100%;
      min-height: 56px;
      max-height: 190px;
      resize: none;
      padding: 13px 14px;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: var(--panel2);
      color: var(--text);
      outline: none;
      font-size: 16px;
      line-height: 1.45;
    }

    textarea:focus {
      border-color: var(--accent);
    }

    .composer-row {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 8px;
      margin-top: 8px;
    }

    .bottom-settings {
      margin-top: 8px;
    }

    .bottom-settings > summary {
      list-style: none;
      min-height: 38px;
      padding: 9px 10px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: var(--panel2);
      color: var(--muted);
      font-size: 13px;
      font-weight: 800;
      cursor: pointer;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }

    .bottom-settings > summary::-webkit-details-marker {
      display: none;
    }

    .bottom-settings > summary::after {
      content: "열기";
      color: var(--accent);
      font-size: 12px;
    }

    .bottom-settings[open] > summary::after {
      content: "닫기";
    }

    .settings-grid {
      display: grid;
      grid-template-columns: 1fr;
      gap: 8px;
      margin-top: 8px;
    }

    .number-row {
      display: grid;
      grid-template-columns: 1fr 110px;
      gap: 8px;
      align-items: center;
      padding: 10px 11px;
      border: 1px solid var(--border);
      border-radius: 12px;
      background: var(--panel2);
      color: var(--muted);
      font-size: 13px;
      min-height: 42px;
    }

    .number-row input {
      width: 100%;
      padding: 8px 9px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      text-align: right;
      font-size: 14px;
    }

    .context-total {
      padding: 9px 11px;
      border: 1px dashed var(--border);
      border-radius: 12px;
      background: var(--bg);
      color: var(--muted);
      font-size: 12px;
      line-height: 1.4;
    }

    .settings-row {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 8px;
      align-items: center;
    }

    .system-row {
      display: grid;
      grid-template-columns: 1fr;
      gap: 6px;
      padding: 10px 11px;
      border: 1px solid var(--border);
      border-radius: 12px;
      background: var(--panel2);
      color: var(--muted);
      font-size: 13px;
    }

    .system-row textarea {
      min-height: 74px;
      max-height: 180px;
      padding: 10px 11px;
      border-radius: 10px;
      background: var(--bg);
      font-size: 14px;
    }

    .options {
      display: grid;
      grid-template-columns: 1fr 1fr 1fr;
      gap: 8px;
    }

    label.option {
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 10px 11px;
      border: 1px solid var(--border);
      border-radius: 12px;
      background: var(--panel2);
      color: var(--muted);
      font-size: 13px;
      min-height: 42px;
    }

    input[type="checkbox"] {
      width: 18px;
      height: 18px;
      accent-color: var(--accent);
    }

    .drawer-overlay {
      display: none;
      position: fixed;
      z-index: 80;
      inset: 0;
      background: var(--overlay);
    }

    .drawer-overlay.open {
      display: block;
    }

    .drawer {
      width: min(82vw, 380px);
      height: 100dvh;
      padding: calc(12px + env(safe-area-inset-top)) 12px calc(12px + env(safe-area-inset-bottom));
      background: var(--panel);
      border-right: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      gap: 10px;
      box-shadow: 14px 0 38px rgba(0,0,0,.4);
    }

    .drawer-head {
      display: grid;
      grid-template-columns: 1fr 44px;
      gap: 8px;
      align-items: center;
    }

    .drawer-title {
      font-size: 18px;
      font-weight: 900;
    }

    .drawer-actions {
      display: grid;
      grid-template-columns: 1fr;
      gap: 8px;
    }

    .chat-list {
      flex: 1;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 8px;
      padding-right: 2px;
    }

    .chat-item {
      display: grid;
      grid-template-columns: 1fr 42px;
      gap: 6px;
      align-items: stretch;
    }

    .chat-open {
      text-align: left;
      min-height: 52px;
      padding: 9px 10px;
      overflow: hidden;
    }

    .chat-open.active {
      border-color: var(--accent);
    }

    .chat-title {
      font-size: 14px;
      font-weight: 800;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .chat-meta {
      margin-top: 3px;
      color: var(--muted);
      font-size: 12px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .delete-chat-btn {
      min-height: 52px;
      padding: 0;
      color: var(--danger);
    }

    .modal-overlay {
      display: none;
      position: fixed;
      z-index: 100;
      inset: 0;
      background: var(--overlay);
      padding: calc(14px + env(safe-area-inset-top)) 14px calc(14px + env(safe-area-inset-bottom));
      align-items: center;
      justify-content: center;
    }

    .modal-overlay.open {
      display: flex;
    }

    .modal {
      width: min(900px, 100%);
      max-height: 92dvh;
      overflow: auto;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 14px;
      box-shadow: 0 18px 50px rgba(0,0,0,.4);
    }

    .modal-title {
      font-weight: 900;
      margin-bottom: 8px;
    }

    .modal-desc {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.45;
      margin-bottom: 10px;
    }

    .modal textarea {
      min-height: 220px;
      max-height: 48dvh;
    }

    .modal-actions {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
      margin-top: 10px;
    }

    @media (min-width: 700px) {
      .app {
        border-left: 1px solid var(--border);
        border-right: 1px solid var(--border);
      }

      .msg {
        font-size: 16px;
      }

      .msg.user {
        margin-left: 90px;
      }

      .msg.assistant {
        margin-right: 90px;
      }

      .composer-row {
        grid-template-columns: 1fr 120px;
      }
    }

    @media (max-width: 520px) {
      .title {
        font-size: 16px;
      }

      button {
        padding-left: 11px;
        padding-right: 11px;
      }

      .options {
        grid-template-columns: 1fr;
      }
    }


    /* Unified dark/light theme and raised-panel edge treatment. */
    :root {
      color-scheme: dark;
      --bg: #101216;
      --panel: #171a20;
      --panel2: #20242c;
      --panel-raised: #1d2129;
      --panel-inset: #12151a;
      --text: #eef1f5;
      --muted: #9ca5b3;
      --border: #303640;
      --border-strong: #454d5b;
      --edge-highlight: rgba(255,255,255,.105);
      --accent: #8eabff;
      --accent-strong: #7196ff;
      --danger: #ff7d83;
      --user: #26334c;
      --assistant: #1a1e25;
      --thinking: #131922;
      --overlay: rgba(0,0,0,.62);
      --shadow: rgba(0,0,0,.38);
      --action-bg: rgba(255,255,255,.035);
      --error-bg: #211316;
      --hover-bg: #272c35;
    }

    html[data-theme="light"] {
      color-scheme: light;
      --bg: #eef1f5;
      --panel: #f8f9fb;
      --panel2: #ffffff;
      --panel-raised: #ffffff;
      --panel-inset: #f1f3f6;
      --text: #1d232d;
      --muted: #667080;
      --border: #d5dae2;
      --border-strong: #bcc4cf;
      --edge-highlight: rgba(255,255,255,.96);
      --accent: #4169c8;
      --accent-strong: #315ab9;
      --danger: #c64750;
      --user: #dfe8fb;
      --assistant: #ffffff;
      --thinking: #f4f6f9;
      --overlay: rgba(30,36,46,.28);
      --shadow: rgba(37,44,56,.16);
      --action-bg: rgba(31,42,58,.04);
      --error-bg: #fff0f1;
      --hover-bg: #f0f2f6;
    }

    .topbar, .composer, .drawer, .gpu-monitor {
      background: var(--panel);
    }

    button, select, textarea, input {
      transition: background-color .15s ease, border-color .15s ease, color .15s ease, box-shadow .15s ease;
    }

    button:hover:not(:disabled) {
      background: var(--hover-bg);
      border-color: var(--border-strong);
    }

    button.primary:hover:not(:disabled) {
      background: var(--accent-strong);
    }

    button.primary {
      background: var(--accent);
      color: #0d1420;
    }

    html[data-theme="light"] button.primary {
      color: #ffffff;
    }

    .msg.error {
      background: var(--error-bg);
    }

    .msg-action-btn {
      background: var(--action-bg);
    }

    .composer-input-row {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 54px;
      align-items: end;
      gap: 8px;
    }

    .composer-input-row textarea {
      min-width: 0;
      width: 100%;
      height: 54px;
      min-height: 54px;
      margin: 0;
      overflow-y: auto;
    }

    .composer-controls-row {
      display: grid;
      grid-template-columns: 40px minmax(0, 1fr);
      align-items: start;
      gap: 8px;
      margin-top: 9px;
    }

    .attach-btn {
      width: 40px;
      min-width: 40px;
      height: 40px;
      min-height: 40px;
      padding: 0;
      border-radius: 12px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 24px;
      line-height: 1;
      font-weight: 500;
      background: var(--panel2);
      border-color: var(--border);
      box-shadow: inset 0 1px 0 var(--edge-highlight);
    }

    .attachment-input {
      display: none;
    }

    .pending-attachments {
      display: none;
      flex-wrap: wrap;
      gap: 6px;
      margin: 0 0 8px;
    }

    .pending-attachments.visible {
      display: flex;
    }

    .attachment-chip,
    .message-attachment {
      max-width: 100%;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 8px;
      border: 1px solid var(--border);
      border-radius: 10px;
      background: var(--action-bg);
      color: var(--muted);
      font-size: 12px;
      line-height: 1.2;
    }

    .attachment-chip-name,
    .message-attachment-name {
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .attachment-chip-remove {
      width: 22px;
      min-width: 22px;
      height: 22px;
      min-height: 22px;
      padding: 0;
      border: 0;
      border-radius: 7px;
      background: transparent;
      color: var(--muted);
      font-size: 16px;
      line-height: 1;
    }

    .message-attachments {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin: 2px 0 8px;
    }

    .send-stop-btn {
      width: 54px;
      min-width: 54px;
      height: 54px;
      min-height: 54px;
      padding: 0;
      border-radius: 14px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 25px;
      line-height: 1;
      font-weight: 800;
      align-self: end;
    }

    .send-stop-btn.running {
      background: var(--panel2);
      border: 1px solid var(--border-strong);
      color: var(--danger);
      font-size: 18px;
      box-shadow: inset 0 1px 0 var(--edge-highlight);
    }

    .bottom-settings {
      margin-top: 0;
      border-radius: 15px;
      min-width: 0;
    }

    .bottom-settings > summary {
      min-height: 40px;
      height: 40px;
      background: var(--panel2);
      border-color: var(--border);
      box-shadow: inset 0 1px 0 var(--edge-highlight);
    }

    .bottom-settings[open] {
      padding: 6px;
      background: var(--panel-raised);
      border: 1px solid var(--border-strong);
      box-shadow:
        inset 0 1px 0 var(--edge-highlight),
        0 -7px 24px var(--shadow);
    }

    .bottom-settings[open] > summary {
      background: var(--panel2);
      border-color: var(--border-strong);
    }

    .bottom-settings[open] .settings-grid {
      padding: 2px;
    }

    .number-row, .system-row, label.option, .theme-row {
      background: var(--panel2);
      border-color: var(--border);
      box-shadow: inset 0 1px 0 var(--edge-highlight);
    }

    .number-row input, .system-row textarea, .context-total {
      background: var(--panel-inset);
    }

    .theme-row {
      display: grid;
      grid-template-columns: 1fr minmax(120px, 180px);
      gap: 8px;
      align-items: center;
      padding: 10px 11px;
      border: 1px solid var(--border);
      border-radius: 12px;
      color: var(--muted);
      font-size: 13px;
    }

    .theme-row select {
      padding: 8px 10px;
      font-size: 14px;
      text-align-last: right;
    }

    .drawer, .modal {
      border-color: var(--border-strong);
      box-shadow: 14px 0 38px var(--shadow), inset 0 1px 0 var(--edge-highlight);
    }

    .modal {
      box-shadow: 0 18px 50px var(--shadow), inset 0 1px 0 var(--edge-highlight);
    }

    .chat-item {
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 6px;
    }

    .chat-actions {
      display: grid;
      grid-template-columns: 38px 38px;
      gap: 5px;
    }

    .rename-chat-btn,
    .delete-chat-btn {
      width: 38px;
      min-width: 38px;
      min-height: 52px;
      padding: 0;
    }

    .rename-chat-btn {
      color: var(--accent);
      font-size: 16px;
    }

    /* Hardware + last inference + current context stay on exactly one line. */
    .gpu-monitor {
      display: none;
      flex-direction: row;
      align-items: center;
      width: 100%;
      min-width: 0;
      gap: 0;
      padding: 5px 10px 6px;
      font-size: 11.5px;
      white-space: nowrap;
      overflow: hidden;
    }

    .gpu-monitor.visible {
      display: flex;
    }

    .gpu-status-line {
      width: 100%;
      min-width: 0;
      display: flex;
      align-items: center;
      justify-content: flex-start;
      gap: 0;
      white-space: nowrap;
      overflow: visible;
      line-height: 1.25;
    }

    .gpu-hardware,
    .gpu-runtime {
      flex: 0 0 auto;
      white-space: nowrap;
    }

    .gpu-runtime {
      color: var(--text);
    }

    @media (max-width: 520px) {
      .gpu-monitor {
        padding-left: 7px;
        padding-right: 7px;
      }

      .gpu-status-line {
        gap: 0;
      }

      .composer-input-row {
        grid-template-columns: minmax(0, 1fr) 52px;
      }

      .composer-input-row textarea {
        height: 52px;
        min-height: 52px;
      }

      .send-stop-btn {
        width: 52px;
        min-width: 52px;
        height: 52px;
        min-height: 52px;
      }
    }

    .bottom-settings[open] .settings-grid{max-height:min(520px,62dvh);overflow:auto;overscroll-behavior:contain;padding:4px;gap:10px}
    .bottom-settings > summary{min-height:42px;height:auto;padding:7px 12px;gap:8px;flex-wrap:wrap}
    .summary-left{display:flex;align-items:center;gap:6px;flex-wrap:wrap;min-width:0;flex:1 1 auto}
    .summary-title{font-weight:800;color:var(--text);font-size:13px;margin-right:2px;white-space:nowrap}
    .summary-chip{display:inline-flex;align-items:center;padding:2px 8px;border-radius:999px;font-size:11.5px;font-weight:600;background:var(--panel-inset);border:1px solid var(--border);color:var(--muted);max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
    .settings-row{display:grid;grid-template-columns:minmax(0,1fr) auto auto;gap:8px;align-items:center;min-width:0;padding:8px 10px;background:var(--panel2);border:1px solid var(--border);border-radius:12px;box-shadow:inset 0 1px 0 var(--edge-highlight)}
    .settings-row button{min-height:38px;padding:7px 12px;font-size:13px;white-space:nowrap}
    .settings-core-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
    .setting-card{display:flex;flex-direction:column;justify-content:space-between;gap:7px;padding:10px 12px;background:var(--panel2);border:1px solid var(--border);border-radius:12px;box-shadow:inset 0 1px 0 var(--edge-highlight);min-width:0}
    .setting-card-head{display:flex;align-items:baseline;justify-content:space-between;gap:6px;flex-wrap:wrap}
    .setting-card-title{font-size:12.5px;font-weight:700;color:var(--text);white-space:nowrap}
    .setting-note{font-size:11.5px;color:var(--muted);line-height:1.3;overflow:hidden;text-overflow:ellipsis}
    .setting-card input[type="number"],.setting-card select{width:100%;padding:8px 10px;border-radius:10px;border:1px solid var(--border);background:var(--panel-inset);color:var(--text);font-size:13.5px;min-height:38px}
    .thinking-effort-row{display:grid;grid-template-columns:minmax(0,1fr) minmax(72px,100px);align-items:center;gap:8px}
    .thinking-effort-row[hidden]{display:none}
    .ctx-presets{display:flex;gap:4px;flex-wrap:wrap}
    .ctx-preset-btn{padding:2px 7px;min-height:22px;font-size:11px;font-weight:600;border-radius:6px;background:var(--panel-inset);border:1px solid var(--border);color:var(--muted);cursor:pointer}
    .ctx-preset-btn:hover{color:var(--text);border-color:var(--accent)}
    .ctx-preset-btn.active{color:var(--accent);border-color:var(--accent);background:var(--action-bg)}
    .quick-toggles-row{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
    .option-pill{display:inline-flex;align-items:center;gap:6px;padding:6px 10px;min-height:38px;border-radius:10px;border:1px solid var(--border);background:var(--panel-inset);color:var(--text);font-size:12.5px;font-weight:600;cursor:pointer;user-select:none;flex:1 1 auto}
    .option-pill input[type="checkbox"]{width:16px;height:16px;margin:0}
    .theme-pill{display:inline-flex;align-items:center;justify-content:space-between;gap:6px;padding:4px 8px 4px 10px;min-height:38px;border-radius:10px;border:1px solid var(--border);background:var(--panel-inset);color:var(--muted);font-size:12.5px;flex:1 1 110px}
    .theme-pill select{width:auto!important;min-height:28px!important;padding:3px 8px!important;border:0!important;background:transparent!important;font-size:12.5px!important;font-weight:700;color:var(--text)}
    .system-prompt-drawer{background:var(--panel2);border:1px solid var(--border);border-radius:12px;box-shadow:inset 0 1px 0 var(--edge-highlight);overflow:hidden}
    .system-prompt-drawer > summary{list-style:none;display:flex;align-items:center;justify-content:space-between;gap:10px;padding:9px 12px;cursor:pointer;user-select:none;font-size:12.5px}
    .system-prompt-drawer > summary::-webkit-details-marker{display:none}
    .system-drawer-title{font-weight:700;color:var(--text);white-space:nowrap}
    .system-drawer-preview{color:var(--muted);font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1 1 auto;text-align:right}
    .system-prompt-drawer[open] .system-drawer-preview{display:none}
    .system-prompt-drawer .system-row{border:0;border-top:1px solid var(--border);border-radius:0;padding:10px 12px;background:transparent;box-shadow:none}
    .model-settings-navigation{display:none}
    [data-api-model-picker]{padding:14px 0;border-bottom:1px solid var(--border);margin-bottom:16px}
    [data-api-model-picker] label{display:grid;gap:8px;margin-bottom:10px}
    [data-api-model-picker] .runtime-actions{display:flex;gap:8px;flex-wrap:wrap}
    .model-run-settings{display:grid;gap:10px;padding:12px;background:var(--panel2);border:1px solid var(--border);border-radius:12px;box-shadow:inset 0 1px 0 var(--edge-highlight)}
    .model-run-settings[hidden]{display:none}
    .model-run-settings .run-head{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;padding-bottom:8px;border-bottom:1px solid var(--border);font-size:13px}
    .model-run-settings .run-head-actions{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
    .model-run-settings .run-apply-btn,.model-run-settings .run-reset-btn{min-height:28px;padding:4px 11px;border-radius:8px;font-size:12px;font-weight:700;cursor:pointer;border:1px solid var(--border-strong);background:var(--panel-inset);color:var(--text)}
    .model-run-settings .run-apply-btn.dirty{background:var(--accent);border-color:var(--accent);color:#fff}
    .model-run-settings .run-apply-btn:disabled,.model-run-settings .run-reset-btn:disabled{opacity:.45;cursor:default}
    .model-run-settings .hint{font-size:12px;color:var(--muted)}
    .model-run-settings .run-status-badge:not(:empty){padding:2px 9px;border-radius:999px;background:var(--action-bg);border:1px solid var(--border-strong);color:var(--accent);font-weight:600;font-size:11.5px}
    .run-section{display:grid;gap:7px}
    .run-section-title{font-size:11.5px;font-weight:700;color:var(--muted);letter-spacing:.2px;margin:2px 0 0}
    .run-fields-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(185px,1fr));gap:8px}
    .run-fields-grid.wide-fields{grid-template-columns:repeat(auto-fill,minmax(240px,1fr))}
    .model-run-settings .number-row{display:flex;flex-direction:column;align-items:stretch;justify-content:space-between;gap:5px;padding:8px 10px;min-height:58px;background:var(--panel-inset);border:1px solid var(--border);border-radius:10px;box-shadow:none}
    .model-run-settings .number-row > span{font-size:11.5px;font-weight:600;color:var(--muted);line-height:1.25}
    .model-run-settings .number-row input,.model-run-settings .number-row select{width:100%;padding:7px 9px;min-height:34px;border-radius:8px;border:1px solid var(--border);background:var(--panel2);color:var(--text);font-size:13px;text-align:left}
    .run-stage-group{display:grid;gap:6px;margin-top:2px}
    .run-stage-details{min-width:0;border:1px solid var(--border);border-radius:10px;background:var(--panel-inset);padding:8px 10px;overflow-wrap:anywhere}
    .run-stage-details > summary{cursor:pointer;font-size:12.5px;font-weight:700;color:var(--text);padding:2px 0;user-select:none}
    .run-stage-details[open] > summary{margin-bottom:8px;padding-bottom:6px;border-bottom:1px solid var(--border)}
    .sampling-drawer-body{border-top:1px solid var(--border);padding:10px 12px;display:grid;gap:8px}
    .sampling-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
    .sampling-field{display:flex;flex-direction:column;gap:4px;min-width:0}
    .sampling-field span{font-size:11.5px;font-weight:600;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    .sampling-field input{width:100%;padding:7px 9px;min-height:34px;border-radius:8px;border:1px solid var(--border);background:var(--panel-inset);color:var(--text);font-size:13px}
    .sampling-actions{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
    .sampling-reset-btn{min-height:30px;padding:4px 10px;border-radius:8px;font-size:12px;font-weight:600;color:var(--muted)}
    @media (max-width: 640px){
      .topbar{height:auto;min-height:48px;padding:6px 8px;gap:5px;grid-template-columns:36px minmax(0,1fr) auto auto auto}
      .icon-btn{width:36px;min-width:36px;height:36px;min-height:36px;border-radius:10px;font-size:18px}
      .title{font-size:14.5px}
      .subtitle{margin-top:2px;font-size:11px}
      .status{font-size:10.5px;max-width:64px;overflow:hidden;text-overflow:ellipsis}
      .topbar [data-inference-settings],.topbar .manager-link{font-size:11px;padding:5px 7px;min-height:32px;border-radius:9px}
      .gpu-monitor{padding:3px 8px 4px;font-size:10.5px;overflow-x:auto}
      .chat{padding:8px 8px 12px}
      .msg{margin-bottom:9px;padding:10px 11px;border-radius:12px;font-size:14.5px;line-height:1.5}
      .msg.user{margin-left:14px}
      .msg.assistant{margin-right:4px}
      .thinking-box,.search-box{margin-bottom:8px;padding:8px 9px;font-size:12.5px}
      .msg-actions{gap:5px;margin-top:8px;padding-top:6px;flex-wrap:wrap}
      .msg-action-btn{min-height:30px;padding:5px 9px;border-radius:8px;font-size:12px}
      .message-metrics{margin-top:7px;padding-top:5px;font-size:10.5px}
      .composer{padding:7px 8px calc(7px + env(safe-area-inset-bottom))}
      .composer-input-row{grid-template-columns:minmax(0,1fr) 44px;gap:6px}
      .composer-input-row textarea{height:44px;min-height:44px;padding:10px 11px;font-size:15px;border-radius:12px}
      .send-stop-btn{width:44px;min-width:44px;height:44px;min-height:44px;border-radius:12px}
      .composer-controls-row{grid-template-columns:36px minmax(0,1fr);gap:6px;margin-top:6px}
      .attach-btn{width:36px;min-width:36px;height:36px;min-height:36px;border-radius:10px;font-size:21px}
      .bottom-settings > summary{min-height:36px;padding:5px 9px;gap:6px;flex-wrap:nowrap;overflow:hidden}
      .bottom-settings > summary .summary-title{display:none}
      .bottom-settings > summary .summary-left{flex-wrap:nowrap;overflow-x:auto;scrollbar-width:none;gap:4px}
      .bottom-settings > summary .summary-left::-webkit-scrollbar{display:none}
      .bottom-settings > summary .summary-chip{font-size:10.5px;padding:2px 7px;flex:0 0 auto;max-width:155px}
      .bottom-settings[open] .settings-grid{max-height:min(460px,56dvh);padding:4px 2px;gap:8px}
      .settings-core-grid{grid-template-columns:1fr}
      .settings-row{grid-template-columns:minmax(0,1fr) auto}
      .settings-row .preset-Variables-btn{grid-column:1/-1}
      .sampling-grid{grid-template-columns:repeat(2,minmax(0,1fr))}
    }
  </style>
</head>

<body>
  <div id="drawerOverlay" class="drawer-overlay">
    <aside class="drawer">
      <div class="drawer-head">
        <div class="drawer-title">채팅 내역</div>
        <button class="icon-btn" onclick="closeDrawer()">×</button>
      </div>

      <div class="drawer-actions">
        <button class="primary" onclick="newChat()">새 채팅</button>
      </div>

      <div id="chatList" class="chat-list"></div>
    </aside>
  </div>

  <div class="app">
    <div class="topbar">
      <button class="icon-btn" onclick="openDrawer()">☰</button>
      <div class="title-wrap">
        <div id="currentTitle" class="title">illama</div>
        <div id="currentSubTitle" class="subtitle">채팅을 선택하거나 새 채팅을 시작</div>
      </div>
      <div id="status" class="status">loading</div>
      <button type="button" class="manager-link" onclick="location.href='/manager/'">PC · 모델 설정</button>
      <button type="button" data-inference-settings>API 연결</button>
    </div>

    <div id="gpuStatus" class="gpu-monitor" aria-live="polite"></div>

    <div id="chat" class="chat"></div>

    <div class="composer">
      <div id="pendingAttachments" class="pending-attachments" aria-live="polite"></div>

      <div class="composer-input-row">
        <textarea id="input" placeholder="메시지 입력"></textarea>
        <button id="sendStopBtn" class="send-stop-btn primary" onclick="handleSendStop()" aria-label="보내기" title="보내기">↑</button>
      </div>

      <div class="composer-controls-row">
        <button id="attachBtn" class="attach-btn" type="button" onclick="openAttachmentPicker()" aria-label="파일 첨부" title="파일 첨부">+</button>
        <input id="attachmentInput" class="attachment-input" type="file" multiple>

        <details id="settingsDetails" class="bottom-settings">
          <summary>
            <span class="summary-left">
              <span class="summary-title">모델 / 설정</span>
              <span id="summaryModelChip" class="summary-chip">모델 확인 중</span>
              <span id="summaryThinkChip" class="summary-chip">사고: 기본값</span>
              <span id="summaryCtxChip" class="summary-chip">CTX 256K</span>
            </span>
          </summary>
        <div class="settings-grid">
          <div class="settings-row">
            <select id="modelSelect" aria-label="로컬 모델"></select>
            <button type="button" onclick="loadModels()">새로고침</button>
            <button type="button" class="preset-Variables-btn" onclick="location.href='/manager/#settings'">프리셋 편집</button>
          </div>

          <div class="settings-core-grid">
            <div class="setting-card">
              <div class="setting-card-head">
                <span class="setting-card-title">사고 강도</span>
                <span id="thinkingNote" class="setting-note" role="status"></span>
              </div>
              <select id="thinkingSelect" aria-label="사고 강도"><option value="default">모델 기본값</option></select>
              <label id="thinkingEffortRow" class="thinking-effort-row" hidden>
                <span id="thinkingEffortRange" class="setting-note"></span>
                <input id="thinkingEffortInput" type="number" inputmode="numeric" step="1" required disabled
                       aria-label="사고 강도 직접 입력" aria-describedby="thinkingEffortRange">
              </label>
            </div>

            <div class="setting-card">
              <div class="setting-card-head">
                <span class="setting-card-title">대화 기능 · 테마</span>
              </div>
              <div class="quick-toggles-row">
                <label class="option-pill">
                  <input id="keepScrollToggle" type="checkbox" checked>
                  <span>자동 스크롤</span>
                </label>
                <label class="option-pill">
                  <input id="webSearchToggle" type="checkbox">
                  <span>인터넷 검색</span>
                </label>
                <label class="option-pill">
                  <input id="mathToolsToggle" type="checkbox" checked>
                  <span>수학·그래프 도구</span>
                </label>
                <label class="theme-pill">
                  <span>테마</span>
                  <select id="themeSelect" aria-label="theme">
                    <option value="dark">다크</option>
                    <option value="light">라이트</option>
                  </select>
                </label>
              </div>
            </div>

            <div class="setting-card">
              <div class="setting-card-head">
                <span class="setting-card-title">입력 컨텍스트 (총 한도)</span>
                <div class="ctx-presets" data-ctx-target="inputCtxInput">
                  <button type="button" class="ctx-preset-btn" data-val="32768">32K</button>
                  <button type="button" class="ctx-preset-btn" data-val="65536">64K</button>
                  <button type="button" class="ctx-preset-btn" data-val="131072">128K</button>
                  <button type="button" class="ctx-preset-btn" data-val="262144">256K</button>
                  <button type="button" class="ctx-preset-btn" data-val="524288">512K</button>
                  <button type="button" class="ctx-preset-btn" data-val="1048576">1M</button>
                </div>
              </div>
              <input id="inputCtxInput" type="number" min="1152" max="1048576" step="1024" value="262144">
            </div>

            <div class="setting-card">
              <div class="setting-card-head">
                <span class="setting-card-title">출력 컨텍스트 (최대 생성)</span>
                <div class="ctx-presets" data-ctx-target="numPredictInput">
                  <button type="button" class="ctx-preset-btn" data-val="4096">4K</button>
                  <button type="button" class="ctx-preset-btn" data-val="8192">8K</button>
                  <button type="button" class="ctx-preset-btn" data-val="16384">16K</button>
                  <button type="button" class="ctx-preset-btn" data-val="32768">32K</button>
                  <button type="button" class="ctx-preset-btn" data-val="65536">64K</button>
                  <button type="button" class="ctx-preset-btn" data-val="131072">128K</button>
                  <button type="button" class="ctx-preset-btn" data-val="262144">256K</button>
                </div>
              </div>
              <input id="numPredictInput" type="number" min="128" max="1048576" step="128" value="4096">
            </div>
          </div>

          <details class="system-prompt-drawer sampling-drawer">
            <summary>
              <span class="system-drawer-title">샘플링 설정</span>
              <span id="samplingPreview" class="system-drawer-preview">모델 기본값</span>
            </summary>
            <div class="sampling-drawer-body">
              <div class="sampling-grid">
                <label class="sampling-field"><span>Temperature</span><input id="samplingTemperature" type="number" min="0" max="2" step="0.05" placeholder="기본값 (0.8)"></label>
                <label class="sampling-field"><span>Top-P</span><input id="samplingTopP" type="number" min="0" max="1" step="0.01" placeholder="기본값 (0.95)"></label>
                <label class="sampling-field"><span>Top-K</span><input id="samplingTopK" type="number" min="0" max="1000" step="1" placeholder="기본값 (40)"></label>
                <label class="sampling-field"><span>Min-P</span><input id="samplingMinP" type="number" min="0" max="1" step="0.01" placeholder="기본값 (0.05)"></label>
                <label class="sampling-field"><span>Repeat Penalty</span><input id="samplingRepeatPenalty" type="number" min="0" max="3" step="0.05" placeholder="기본값 (1.0)"></label>
                <label class="sampling-field"><span>Presence Penalty</span><input id="samplingPresencePenalty" type="number" min="-2" max="2" step="0.05" placeholder="기본값 (0.0)"></label>
                <label class="sampling-field"><span>Frequency Penalty</span><input id="samplingFrequencyPenalty" type="number" min="-2" max="2" step="0.05" placeholder="기본값 (0.0)"></label>
                <label class="sampling-field"><span>DRY Multiplier</span><input id="samplingDryMultiplier" type="number" min="0" max="5" step="0.05" placeholder="기본값 (0 · 끔)"></label>
                <label class="sampling-field"><span>DRY Base</span><input id="samplingDryBase" type="number" min="1" max="5" step="0.05" placeholder="기본값 (1.75)"></label>
                <label class="sampling-field"><span>DRY Allowed Len</span><input id="samplingDryAllowedLength" type="number" min="0" max="64" step="1" placeholder="기본값 (2)"></label>
                <label class="sampling-field"><span>Seed</span><input id="samplingSeed" type="number" step="1" placeholder="랜덤 (-1)"></label>
              </div>
              <div class="sampling-actions">
                <span class="setting-note">비워두면 모델 기본값 사용</span>
                <button id="samplingResetBtn" type="button" class="sampling-reset-btn">초기화</button>
              </div>
            </div>
          </details>

          <details class="system-prompt-drawer">
            <summary>
              <span class="system-drawer-title">시스템 프롬프트 (System)</span>
              <span id="systemPromptPreview" class="system-drawer-preview">You are an abliterated model.</span>
            </summary>
            <label class="system-row">
              <textarea id="systemPromptInput">You are an abliterated model.</textarea>
            </label>
          </details>

          <form id="record-storage-form" class="settings-row">
<label>기록 저장 폴더 <input name="folder" type="text" placeholder="폴더의 전체 경로" autocomplete="off" spellcheck="false"></label>
<button type="submit">저장 위치 적용</button>
<output aria-live="polite"></output>
          </form>
          <section id="modelRunSettings" class="model-run-settings" aria-label="모델 실행 설정" hidden></section>
        </div>
        </details>
      </div>
    </div>
  </div>

  <div id="editOverlay" class="modal-overlay">
    <div class="modal">
      <div id="editTitle" class="modal-title">메시지 수정</div>
      <div id="editDesc" class="modal-desc"></div>
      <textarea id="editTextarea"></textarea>
      <div class="modal-actions">
        <button onclick="closeEditModal()">취소</button>
        <button class="primary" onclick="saveEditedMessage()">저장</button>
      </div>
    </div>
  </div>

<script>
let messages = [];
let isSending = false;
let currentController = null;
let currentChatId = null;
let chatMetas = [];
let editIndex = null;
let gpuMonitorTimer = null;
let currentRuntimeStats = {last_inference_seconds: null, context_tokens: null};
let pendingAttachments = [];
const MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024;

const LAST_CHAT_KEY = "ollama_mobile_ui_last_chat_v3";
const THEME_KEY = "ollama_mobile_ui_theme_v1";
const DEFAULT_SYSTEM_PROMPT = "You are an abliterated model.";

const chatEl = document.getElementById("chat");
const inputEl = document.getElementById("input");
const modelSelect = document.getElementById("modelSelect");
const statusEl = document.getElementById("status");
const gpuStatusEl = document.getElementById("gpuStatus");
const sendStopBtn = document.getElementById("sendStopBtn");
const attachBtn = document.getElementById("attachBtn");
const attachmentInput = document.getElementById("attachmentInput");
const pendingAttachmentsEl = document.getElementById("pendingAttachments");
const thinkingSelect = document.getElementById("thinkingSelect");
const thinkingNote = document.getElementById("thinkingNote");
const thinkingEffortRow = document.getElementById("thinkingEffortRow");
const thinkingEffortInput = document.getElementById("thinkingEffortInput");
const thinkingEffortRange = document.getElementById("thinkingEffortRange");
let thinkingRevision = 0, thinkingModel = '', thinkingReady = Promise.resolve();
let thinkingBounds = null, thinkingPreference = 'default';

function updateThinkingInput() {
  const manual = thinkingSelect.value === 'custom' && thinkingBounds !== null;
  thinkingEffortRow.hidden = !manual;
  thinkingEffortInput.disabled = !manual;
}

function thinkingSelection() {
  if (thinkingSelect.value !== 'custom') return thinkingSelect.value;
  const value = thinkingEffortInput.valueAsNumber;
  return thinkingBounds && Number.isSafeInteger(value) && thinkingEffortInput.validity.valid
    ? 'effort:' + value : null;
}

function validateThinkingInput() {
  if (thinkingSelection() !== null) return true;
  settingsDetails.open = true;
  setStatus('사고 강도 입력값을 확인하십시오.');
  thinkingEffortInput.reportValidity();
  return false;
}

function loadThinking(model, preferred = 'default', refresh = false) {
  const revision = ++thinkingRevision;
  thinkingModel = model;
  thinkingPreference = preferred;
  thinkingBounds = null;
  thinkingSelect.disabled = true;
  thinkingSelect.replaceChildren(new Option('모델 기본값', 'default'));
  updateThinkingInput();
  thinkingNote.textContent = '사고 단계 확인 중…';
  thinkingReady = (async () => {
    try {
      const res = await fetch('/model_thinking?model=' + encodeURIComponent(model) + (refresh ? '&refresh=1' : ''), {cache:'no-store'});
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || '지원 정보 조회 실패');
      if (revision !== thinkingRevision) return;
      thinkingSelect.replaceChildren(...data.choices.map(c => new Option(c.label, c.id)));
      thinkingSelect.value = data.choices.some(c => c.id === preferred) ? preferred : 'default';
      thinkingBounds = data.numeric_range || null;
      if (thinkingBounds) {
        const {min, max, initial} = thinkingBounds;
        thinkingSelect.add(new Option('직접 입력', 'custom'));
        thinkingEffortInput.min = String(min);
        thinkingEffortInput.max = String(max);
        thinkingEffortInput.value = String(initial);
        thinkingEffortRange.textContent = `${min}–${max} 사이 정수`;
        if (/^effort:[0-9]+$/.test(preferred)) {
          const value = Number(preferred.slice('effort:'.length));
          if (Number.isSafeInteger(value) && min <= value && value <= max) {
            thinkingSelect.value = 'custom';
            thinkingEffortInput.value = String(value);
          }
        }
      }
      updateThinkingInput();
      thinkingPreference = thinkingSelection();
      thinkingNote.textContent = data.note || '';
      thinkingSelect.disabled = thinkingSelect.options.length < 2;
    } catch (error) {
      if (revision !== thinkingRevision) return;
      thinkingNote.textContent = '지원 정보를 확인하지 못했습니다. 모델 기본값을 사용합니다.';
    }
    window.BoundedSelect?.sync(thinkingSelect);
    if (typeof updateSettingsSummary === "function") updateSettingsSummary();
  })();
  return thinkingReady;
}
function savedThinking(settings = {}) {
  if (typeof settings.thinking_selection === 'string') return settings.thinking_selection;
  return settings.think === false ? 'off' : settings.think === true ? 'on' :
    typeof settings.think === 'string' ? 'level:' + settings.think : 'default';
}
const keepScrollToggle = document.getElementById("keepScrollToggle");
const webSearchToggle = document.getElementById("webSearchToggle");
const mathToolsToggle = document.getElementById("mathToolsToggle");
const systemPromptInput = document.getElementById("systemPromptInput");
const inputCtxInput = document.getElementById("inputCtxInput");
const numPredictInput = document.getElementById("numPredictInput");
const settingsDetails = document.getElementById("settingsDetails");
const themeSelect = document.getElementById("themeSelect");
const themeColorMeta = document.getElementById("themeColorMeta");
const editOverlay = document.getElementById("editOverlay");
const editTextarea = document.getElementById("editTextarea");
const editTitle = document.getElementById("editTitle");
const editDesc = document.getElementById("editDesc");
const drawerOverlay = document.getElementById("drawerOverlay");
const chatList = document.getElementById("chatList");
const currentTitle = document.getElementById("currentTitle");
const currentSubTitle = document.getElementById("currentSubTitle");

function setStatus(text) {
  statusEl.textContent = text;
}

let latestGpuStats = [];

function formatGpuLine(gpu) {
  const used = Number.isFinite(gpu.memory_used_mib) ? gpu.memory_used_mib : null;
  const total = Number.isFinite(gpu.memory_total_mib) ? gpu.memory_total_mib : null;
  const util = Number.isFinite(gpu.utilization_gpu_percent) ? gpu.utilization_gpu_percent : null;
  const power = Number.isFinite(gpu.power_draw_w) ? gpu.power_draw_w : null;
  const temperature = Number.isFinite(gpu.temperature_gpu_c) ? gpu.temperature_gpu_c : null;

  const vram = used !== null && total !== null
    ? `${(used / 1024).toFixed(1)}/${(total / 1024).toFixed(1)}GB`
    : "N/A";
  const gpuUsage = util !== null ? `${Math.round(util)}%` : "N/A";
  const temperatureUsage = temperature !== null ? `${Math.round(temperature)}C` : "N/A";
  const powerUsage = power !== null ? `${power.toFixed(0)}W` : "N/A";

  return `${vram}  |  ${gpuUsage}  |  ${temperatureUsage}  |  ${powerUsage}`;
}

function formatRuntimeStats() {
  const parts = [];
  const rawSec = currentRuntimeStats && currentRuntimeStats.last_inference_seconds;
  const rawCtx = currentRuntimeStats && currentRuntimeStats.context_tokens;
  const sec = rawSec === null || rawSec === undefined ? NaN : Number(rawSec);
  const ctx = rawCtx === null || rawCtx === undefined ? NaN : Number(rawCtx);
  if (Number.isFinite(sec) && sec >= 0) parts.push(`${sec.toFixed(sec < 10 ? 2 : 1)}s`);
  if (Number.isFinite(ctx) && ctx >= 0) parts.push(`CTX ${Math.round(ctx).toLocaleString()}`);
  return parts.join("  |  ");
}

function fitGpuStatusFont() {
  if (!gpuStatusEl.classList.contains("visible")) return;
  const line = gpuStatusEl.querySelector(".gpu-status-line");
  if (!line) return;

  let size = 11.5;
  gpuStatusEl.style.fontSize = size + "px";
  const minSize = 7.2;
  while (line.scrollWidth > gpuStatusEl.clientWidth && size > minSize) {
    size -= 0.35;
    gpuStatusEl.style.fontSize = size.toFixed(2) + "px";
  }
}

function renderGpuStatus() {
  gpuStatusEl.innerHTML = "";

  const hardwareText = latestGpuStats.map(formatGpuLine).join("   ||   ");
  const runtimeText = formatRuntimeStats();
  if (!hardwareText && !runtimeText) {
    gpuStatusEl.classList.remove("visible");
    return;
  }

  const line = document.createElement("div");
  line.className = "gpu-status-line";

  const statusText = [hardwareText || "N/A", runtimeText].filter(Boolean).join("  |  ");
  const status = document.createElement("span");
  status.className = "gpu-hardware";
  status.textContent = statusText;

  line.appendChild(status);
  line.title = statusText;
  gpuStatusEl.appendChild(line);
  gpuStatusEl.classList.add("visible");

  requestAnimationFrame(fitGpuStatusFont);
}

window.addEventListener("resize", () => requestAnimationFrame(fitGpuStatusFont));

async function loadGpuStats() {
  try {
    const res = await fetch("/gpu_stats", {cache: "no-store"});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "gpu stats failed");
    latestGpuStats = Array.isArray(data.gpus) ? data.gpus : [];
  } catch (e) {
    latestGpuStats = [];
  }
  renderGpuStatus();
}

function startGpuMonitor() {
  if (gpuMonitorTimer) clearInterval(gpuMonitorTimer);
  loadGpuStats();
  gpuMonitorTimer = setInterval(loadGpuStats, 2000);
}

function bindRecordStorage(form) {
  const folder = form.elements.folder;
  const status = form.querySelector('output');
  const apply = form.querySelector('button');
  const display = data => {
    status.textContent = data.available ? '새 기록 저장 위치 · ' + data.folder
      : '새 기록 저장 위치 · 로컬' + (data.folder ? ' (지정 폴더 연결 대기 중)' : '');
  };
  async function request(method, body) {
    const response = await fetch('/api/record-storage', {
      method, headers: {'Content-Type':'application/json', 'X-Record-Storage':'1'},
      ...(body ? {body:JSON.stringify(body)} : {})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || '저장 위치를 확인할 수 없습니다.');
    return data;
  }
  async function refresh() {
    try { const data = await request('GET'); folder.value = data.folder; display(data); }
    catch (error) { status.textContent = error.message; }
  }
  form.onsubmit = async event => {
    event.preventDefault();
    apply.disabled = true;
    try { display(await request('POST', {folder:folder.value.trim()})); }
    catch (error) { status.textContent = error.message; }
    finally { apply.disabled = false; }
  };
  return refresh;
}

const refreshRecordStorage = bindRecordStorage(document.getElementById('record-storage-form'));
document.getElementById('settingsDetails').addEventListener('toggle', event => {
  if (event.currentTarget.open) void refreshRecordStorage();
});

function safeLocalStorageGet(key) {
  try { return localStorage.getItem(key); } catch (e) { return null; }
}

function safeLocalStorageSet(key, value) {
  try { localStorage.setItem(key, value); } catch (e) {}
}

function applyTheme(theme, persist = true) {
  const resolved = theme === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = resolved;
  if (themeSelect) themeSelect.value = resolved;
  if (themeColorMeta) themeColorMeta.setAttribute("content", resolved === "light" ? "#f8f9fb" : "#171a20");
  if (persist) safeLocalStorageSet(THEME_KEY, resolved);
  requestAnimationFrame(fitGpuStatusFont);
}

function initTheme() {
  const saved = safeLocalStorageGet(THEME_KEY);
  applyTheme(saved === "light" ? "light" : "dark", false);
}

function openDrawer() {
  drawerOverlay.classList.add("open");
}

function closeDrawer() {
  drawerOverlay.classList.remove("open");
}

drawerOverlay.addEventListener("click", function(e) {
  if (e.target === drawerOverlay) closeDrawer();
});

function captureChatScroll(forceBottom = false) {
  return {
    top: chatEl.scrollTop,
    follow: keepScrollToggle.checked && (forceBottom ||
      chatEl.scrollHeight - chatEl.clientHeight - chatEl.scrollTop <= 32)
  };
}

function restoreChatScroll(position) {
  // Streaming must reach the new bottom in this frame, without easing.
  chatEl.scrollTop = position.follow ? chatEl.scrollHeight : position.top;
}

// The largest context any local engine here serves (DeepSeek V4.1); 262,144 stays the default for a new chat.
const MAX_CONTEXT = 1048576;
function getOutputCtx() {
  const n = parseInt(numPredictInput.value || "4096", 10);
  if (!Number.isFinite(n)) return 4096;
  return Math.max(128, Math.min(n, MAX_CONTEXT - 1024));
}

function getMaxCtx() {
  const n = parseInt(inputCtxInput.value || "262144", 10);
  return Math.max(getOutputCtx() + 1024, Math.min(Number.isFinite(n) ? n : 262144, MAX_CONTEXT));
}
function getInputCtx() { return getMaxCtx() - getOutputCtx(); }
function formatTokensShort(n) {
  if (!Number.isFinite(n) || n <= 0) return "";
  if (n >= 1048576 && n % 1048576 === 0) return (n / 1048576) + "M";
  if (n >= 1024) return Math.round(n / 1024) + "K";
  return String(n);
}

const SAMPLING_FIELDS = [
  {key: "temperature", id: "samplingTemperature", label: "T", min: 0, max: 2, isInt: false},
  {key: "top_p", id: "samplingTopP", label: "P", min: 0, max: 1, isInt: false},
  {key: "top_k", id: "samplingTopK", label: "K", min: 0, max: 1000, isInt: true},
  {key: "min_p", id: "samplingMinP", label: "MinP", min: 0, max: 1, isInt: false},
  {key: "repeat_penalty", id: "samplingRepeatPenalty", label: "Rep", min: 0, max: 3, isInt: false},
  {key: "presence_penalty", id: "samplingPresencePenalty", label: "Pres", min: -2, max: 2, isInt: false},
  {key: "frequency_penalty", id: "samplingFrequencyPenalty", label: "Freq", min: -2, max: 2, isInt: false},
  {key: "dry_multiplier", id: "samplingDryMultiplier", label: "DRY", min: 0, max: 5, isInt: false},
  {key: "dry_base", id: "samplingDryBase", label: "DryB", min: 1, max: 5, isInt: false},
  {key: "dry_allowed_length", id: "samplingDryAllowedLength", label: "DryL", min: 0, max: 64, isInt: true},
  {key: "seed", id: "samplingSeed", label: "Seed", min: -2147483648, max: 2147483647, isInt: true}
];

function getSamplingSettings() {
  const out = {};
  for (const f of SAMPLING_FIELDS) {
    const el = document.getElementById(f.id);
    if (!el) continue;
    const raw = String(el.value || "").trim();
    if (!raw) continue;
    const n = f.isInt ? parseInt(raw, 10) : parseFloat(raw);
    if (!Number.isFinite(n)) continue;
    out[f.key] = Math.max(f.min, Math.min(n, f.max));
  }
  return out;
}

function applySamplingSettings(settings) {
  const src = (settings && typeof settings.sampling === "object" && settings.sampling) ? settings.sampling : (settings || {});
  for (const f of SAMPLING_FIELDS) {
    const el = document.getElementById(f.id);
    if (!el) continue;
    const v = src[f.key];
    el.value = (typeof v === "number" && Number.isFinite(v)) ? String(v) : "";
  }
}

function updateSamplingPreview() {
  const el = document.getElementById("samplingPreview");
  if (!el) return;
  const active = getSamplingSettings();
  const parts = [];
  for (const f of SAMPLING_FIELDS) {
    if (f.key in active) parts.push(`${f.label} ${active[f.key]}`);
  }
  el.textContent = parts.length ? parts.join(" · ") : "모델 기본값";
}

function updateSettingsSummary() {
  const modelChip = document.getElementById("summaryModelChip");
  const thinkChip = document.getElementById("summaryThinkChip");
  const ctxChip = document.getElementById("summaryCtxChip");
  const sysPreview = document.getElementById("systemPromptPreview");
  if (modelChip) {
    const m = modelSelect.value || "";
    modelChip.textContent = m ? presetName(m) : "모델 미선택";
  }
  if (thinkChip) {
    const manual = thinkingSelect.value === 'custom' && thinkingSelection() !== null;
    const tLabel = manual ? thinkingEffortInput.valueAsNumber : thinkingSelect.selectedOptions[0]?.textContent || "기본값";
    thinkChip.textContent = "사고: " + tLabel;
  }
  if (ctxChip) {
    ctxChip.textContent = `CTX ${formatTokensShort(getMaxCtx())} · 출력 ${formatTokensShort(getOutputCtx())}`;
  }
  if (sysPreview) {
    const text = (systemPromptInput.value || "").trim().replace(/\s+/g, " ");
    sysPreview.textContent = text || "비어 있음";
  }
  updateSamplingPreview();
  for (const group of document.querySelectorAll(".ctx-presets")) {
    const target = document.getElementById(group.dataset.ctxTarget);
    if (!target) continue;
    const cur = Number(target.value);
    for (const btn of group.querySelectorAll(".ctx-preset-btn")) {
      btn.classList.toggle("active", Number(btn.dataset.val) === cur);
    }
  }
}

function normalizeContextInputs() {
  inputCtxInput.value = String(getMaxCtx());
  numPredictInput.value = String(getOutputCtx());
  updateSettingsSummary();
}

function getNumPredict() {
  return getOutputCtx();
}

function getNumCtx() {
  return Math.min(getInputCtx() + getOutputCtx(), MAX_CONTEXT);
}

function currentSettings() {
  const inputCtx = getInputCtx();
  const outputCtx = getOutputCtx();
  return {
    thinking_selection: thinkingPreference,
    thinking_model: thinkingModel,
    keep_scroll: keepScrollToggle.checked,
    web_search: webSearchToggle.checked,
    math_tools: mathToolsToggle.checked,
    input_ctx: inputCtx,
    context_limit: getMaxCtx(),
    output_ctx: outputCtx,
    num_predict: outputCtx,
    num_ctx: Math.min(inputCtx + outputCtx, MAX_CONTEXT),
    sampling: getSamplingSettings(),
    system_prompt: systemPromptInput.value || "",
    settings_open: settingsDetails.open
  };
}

function applySettings(settings) {
  mathToolsToggle.checked = settings?.math_tools !== false;
  if (!settings) {
    applySamplingSettings({});
    return;
  }

  loadThinking(modelSelect.value, settings.thinking_model && settings.thinking_model !== modelSelect.value ? "default" : savedThinking(settings));
  if (typeof settings.keep_scroll === "boolean") {
    keepScrollToggle.checked = settings.keep_scroll;
  }
  if (typeof settings.web_search === "boolean") {
    webSearchToggle.checked = settings.web_search;
  }
  const outputCtx = typeof settings.output_ctx === "number"
    ? settings.output_ctx
    : (typeof settings.num_predict === "number" ? settings.num_predict : 4096);

  let inputCtx;
  if (typeof settings.input_ctx === "number") {
    inputCtx = settings.input_ctx;
  } else if (typeof settings.num_ctx === "number") {
    // 기존 저장값은 num_ctx가 총 컨텍스트였으므로 출력 예약분을 뺀다.
    inputCtx = Math.max(1024, settings.num_ctx - outputCtx);
  } else {
    inputCtx = 262144 - outputCtx;
  }

  inputCtxInput.value = String(typeof settings.context_limit === "number" ? settings.context_limit : inputCtx + outputCtx);
  numPredictInput.value = String(outputCtx);
  normalizeContextInputs();
  applySamplingSettings(settings);
  if (typeof settings.system_prompt === "string") {
    systemPromptInput.value = settings.system_prompt;
  } else {
    systemPromptInput.value = DEFAULT_SYSTEM_PROMPT;
  }
  if (typeof settings.settings_open === "boolean") {
    settingsDetails.open = settings.settings_open;
  }
  updateSettingsSummary();
}

function normalizeMessage(m) {
  return {
    role: m.role,
    content: m.content || "",
    thinking: typeof m.thinking === "string" ? m.thinking : "",
    live_inputs: Array.isArray(m.live_inputs) ? m.live_inputs : [],
    search_results: Array.isArray(m.search_results) ? m.search_results : [],
    math_artifacts: Array.isArray(m.math_artifacts) ? m.math_artifacts : [],
    math_tool_results: Array.isArray(m.math_tool_results) ? m.math_tool_results : [],
    attachments: Array.isArray(m.attachments) ? m.attachments : [],
    generation_metrics: m.role === "assistant" && m.generation_metrics && typeof m.generation_metrics === "object" ? m.generation_metrics : null
  };
}

function updateHeader(chat) {
  if (!chat) {
    currentTitle.textContent = "illama";
    currentSubTitle.textContent = "채팅을 선택하거나 새 채팅을 시작";
    updateSettingsSummary();
    return;
  }

  currentTitle.textContent = chat.title || "새 채팅";
  const model = modelSelect.value || chat.model || "";
  currentSubTitle.textContent = model ? presetName(model) : "모델 미선택";
  updateSettingsSummary();
}

function render(followLatest = true) {
  const position = captureChatScroll(followLatest);
  chatEl.innerHTML = "";

  if (messages.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "메시지를 입력하면 대화가 시작된다. 왼쪽 위 메뉴에서 이전 채팅을 열 수 있다.";
    chatEl.appendChild(empty);
    return;
  }

  messages.forEach((m, index) => {
    const div = document.createElement("div");
    div.className = "msg " + m.role;
    div.dataset.index = String(index);
    // edit은 버튼으로만 실행한다.

    const role = document.createElement("span");
    role.className = "role";
    role.textContent = m.role === "user" ? "USER" : "ASSISTANT";
    div.appendChild(role);

    if (m.role === "assistant" && m.search_results && m.search_results.length > 0) {
      const searchBox = document.createElement("details");
      searchBox.className = "search-box";
      searchBox.open = false;

      const summary = document.createElement("summary");
      summary.textContent = "WEB SEARCH";
      searchBox.appendChild(summary);

      m.search_results.forEach((r, idx) => {
        const item = document.createElement("div");
        item.className = "search-item";

        const a = document.createElement("a");
        a.href = r.url || "#";
        a.target = "_blank";
        a.rel = "noreferrer";
        a.textContent = "[" + (idx + 1) + "] " + (r.title || r.url || "result");

        const content = document.createElement("div");
        content.textContent = r.content || "";

        item.appendChild(a);
        item.appendChild(content);
        searchBox.appendChild(item);
      });

      div.appendChild(searchBox);
    }

    if (m.role === "assistant") showThought(div, m);

    if (Array.isArray(m.attachments) && m.attachments.length > 0) {
      const attachmentWrap = document.createElement("div");
      attachmentWrap.className = "message-attachments";
      m.attachments.forEach(att => {
        if (att.kind === "document" || /(?:\.csat\.json|\.(?:docx|html?))$/i.test(att.name || "")) {
          attachmentWrap.appendChild(documentPreview(att, currentChatId));
          return;
        }
        const chip = document.createElement("span");
        chip.className = "message-attachment";
        const name = document.createElement("span");
        name.className = "message-attachment-name";
        const prefix = att.kind === "image" ? "▣ " : "▤ ";
        name.textContent = prefix + (att.name || "첨부 파일");
        chip.appendChild(name);
        attachmentWrap.appendChild(chip);
      });
      div.appendChild(attachmentWrap);
    }

    const body = document.createElement("div");
    body.className = "message-body";
    LLMMath.render(body, m.content || "", m.math_artifacts || [], currentChatId, m.math_tool_results || []);
    div.appendChild(body);

    const actions = document.createElement("div");
    actions.className = "msg-actions";

    if (m.role === "user") {
      const editBtn = document.createElement("button");
      editBtn.className = "msg-action-btn primary-lite";
      editBtn.textContent = "edit";
      editBtn.onclick = (e) => {
        e.stopPropagation();
        openEditModal(index);
      };
      actions.appendChild(editBtn);
    }

    if (m.role === "assistant") {
      const continueBtn = document.createElement("button");
      continueBtn.className = "msg-action-btn primary-lite";
      continueBtn.textContent = "continue";
      continueBtn.onclick = async (e) => {
        e.stopPropagation();
        await continueFromAssistant(index);
      };
      actions.appendChild(continueBtn);

      const rewindBtn = document.createElement("button");
      rewindBtn.className = "msg-action-btn danger-lite";
      rewindBtn.textContent = "rewind";
      rewindBtn.onclick = async (e) => {
        e.stopPropagation();
        await rewindAssistant(index);
      };
      actions.appendChild(rewindBtn);
    }

    if (actions.children.length > 0) {
      div.appendChild(actions);
    }

    if (m.role === "assistant") {
      const metrics = document.createElement("div");
      metrics.className = "message-metrics";
      metrics.title = "프리필은 입력 처리 속도, 디코드는 생성 속도입니다. 생성 수에는 사고 토큰이 포함됩니다. 완료 합계는 이번 요청의 입력과 생성을 더한 값입니다.";
      div.appendChild(metrics);
      window.renderDecodeMetrics(metrics,m,index===messages.length-1);
    }
    chatEl.appendChild(div);
  });

  restoreChatScroll(position);
}

function addError(text) {
  const position = captureChatScroll();
  const div = document.createElement("div");
  div.className = "msg error";
  div.textContent = text;
  chatEl.appendChild(div);
  restoreChatScroll(position);
}

function renderChatList() {
  chatList.innerHTML = "";

  if (!chatMetas.length) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "저장된 채팅 없음";
    chatList.appendChild(empty);
    return;
  }

  chatMetas.forEach(chat => {
    const row = document.createElement("div");
    row.className = "chat-item";

    const openBtn = document.createElement("button");
    openBtn.className = "chat-open";
    if (chat.id === currentChatId) openBtn.classList.add("active");
    openBtn.onclick = async () => {
      await openChat(chat.id);
      closeDrawer();
    };

    const title = document.createElement("div");
    title.className = "chat-title";
    title.textContent = chat.title || "새 채팅";

    const meta = document.createElement("div");
    meta.className = "chat-meta";
    meta.textContent = (chat.updated_at_local || "") + (chat.model ? " · " + presetName(chat.model) : "");

    openBtn.appendChild(title);
    openBtn.appendChild(meta);

    const actions = document.createElement("div");
    actions.className = "chat-actions";

    const renameBtn = document.createElement("button");
    renameBtn.className = "rename-chat-btn";
    renameBtn.textContent = "✎";
    renameBtn.title = "이름 변경";
    renameBtn.setAttribute("aria-label", "채팅 이름 변경");
    renameBtn.onclick = async (e) => {
      e.stopPropagation();
      await renameChatById(chat.id, chat.title || "새 채팅");
    };

    const delBtn = document.createElement("button");
    delBtn.className = "delete-chat-btn";
    delBtn.textContent = "×";
    delBtn.title = "삭제";
    delBtn.setAttribute("aria-label", "채팅 삭제");
    delBtn.onclick = async (e) => {
      e.stopPropagation();
      await deleteChatById(chat.id);
    };

    actions.appendChild(renameBtn);
    actions.appendChild(delBtn);
    row.appendChild(openBtn);
    row.appendChild(actions);
    chatList.appendChild(row);
  });
}

function openEditModal(index) {
  const m = messages[index];
  if (!m || m.role !== "user") return;

  editIndex = index;
  editTextarea.value = m.content || "";
  editTitle.textContent = "사용자 메시지 수정";
  editDesc.textContent = "저장하면 이후 대화는 삭제되고 새 답변을 생성한다.";

  document.querySelectorAll(".msg").forEach(el => el.classList.remove("editing-target"));
  const target = document.querySelector('.msg[data-index="' + index + '"]');
  if (target) target.classList.add("editing-target");

  editOverlay.classList.add("open");
  setTimeout(() => editTextarea.focus(), 50);
}

function closeEditModal() {
  editOverlay.classList.remove("open");
  editIndex = null;
  document.querySelectorAll(".msg").forEach(el => el.classList.remove("editing-target"));
}

async function saveEditedMessage() {
  if (editIndex === null || !validateThinkingInput()) return;

  const edited = editTextarea.value.trim();
  if (!edited) {
    addError("빈 메시지로 수정할 수 없다.");
    return;
  }

  const original = messages[editIndex];
  if (!original) {
    closeEditModal();
    return;
  }

  const role = original.role;
  messages = messages.slice(0, editIndex + 1);
  messages[editIndex] = {
    role: role,
    content: edited,
    thinking: "",
    search_results: [],
    attachments: Array.isArray(original.attachments) ? original.attachments : []
  };

  closeEditModal();
  render();
  await saveCurrentChat();

  await generateAssistantFromCurrentHistory();
}

let modelDisplayNames = new Map();
function presetName(name) {
  const id=String(name||'').replace(/^illama\//,'');
  return modelDisplayNames.get('illama/'+id)||modelDisplayNames.get(id)||(id.startsWith('chimera-')?'프리셋':name);
}
function displayModel(name) {
  const label=presetName(name);if(label!==name)return label;
  if(name.startsWith('illama/'))return name.slice(7)+' · illama';
  if(name.startsWith('llama/'))return name.slice(7)+' · illama';
  if(name.startsWith('illama/'))return name.slice(7)+' · Illama';
  if(name.startsWith('api/'))return 'API · '+name.split('/').slice(2).join('/');
  return name+' · Ollama';
}
function restoreModelSelection(name) {
  if(name==='api/illama-local/deepseek-v4.1-flash-1017-xq-v3')name='illama/deepseek-v4.1-flash-1017-xq-v3';
  if(!name)return;
  if(!Array.from(modelSelect.options).some(option=>option.value===name)){
    const option=new Option(displayModel(name),name);option.hidden=name.startsWith('api/');modelSelect.append(option);
  }
  modelSelect.value=name;
  window.BoundedSelect?.sync(modelSelect);
}
async function chooseChatModel(name) {
  if(!name)return;
  restoreModelSelection(name);
  await loadThinking(name);
  updateHeader(getCurrentMeta());
  await saveCurrentChat();
  await refreshChatsKeepCurrent();
}
let modelLoadRevision=0;
async function loadModels() {
  const revision=++modelLoadRevision;
  try {
    const res=await fetch('/models',{cache:'no-store'}),data=await res.json();
    if(!res.ok)throw new Error(data.error||'model load failed');
    if(revision!==modelLoadRevision)return;
    const before=modelSelect.value;
    const local=(data.models||[]).filter(model=>!model.name.startsWith('api/'));
    local.sort((a,b)=>Number(b.name.startsWith('llama/'))-Number(a.name.startsWith('llama/'))||a.name.localeCompare(b.name));
    modelDisplayNames = new Map(local.filter(m=>m.is_preset&&typeof m.display_name==='string'&&m.display_name.trim()).map(m=>[m.name,m.display_name]));
    modelSelect.replaceChildren(...local.map(model=>new Option(displayModel(model.name),model.name)));
    if(before)restoreModelSelection(before);
    if(!modelSelect.options.length)modelSelect.add(new Option('로컬 모델 없음',''));
    window.BoundedSelect?.sync(modelSelect);
    renderChatList();
    updateHeader(getCurrentMeta());
    await loadThinking(modelSelect.value, thinkingModel === modelSelect.value ? thinkingPreference : 'default', true);
    if(!isSending)setStatus(local.length+' local models');
  } catch(e){setStatus('model error');addError('모델 목록 로드 실패. 연결 설정을 확인하십시오.\n'+e.message);}
}

function getCurrentMeta() {
  return chatMetas.find(c => c.id === currentChatId) || null;
}

async function loadChats(preferredId) {
  setStatus("chats");

  try {
    const res = await fetch("/chats");
    const data = await res.json();

    if (!res.ok) throw new Error(data.error || "chat load failed");

    chatMetas = data.chats || [];

    if (!chatMetas.length) {
      const created = await createChatOnServer();
      await loadChats(created.id);
      return;
    }

    const lastId = preferredId || safeLocalStorageGet(LAST_CHAT_KEY);
    const targetId = chatMetas.some(c => c.id === lastId) ? lastId : chatMetas[0].id;

    await openChat(targetId, false);
    renderChatList();
  } catch (e) {
    setStatus("chat error");
    addError("채팅 목록 로드 실패.\n" + e);
  }
}

async function createChatOnServer() {
  const res = await fetch("/chats", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      model: modelSelect.value || "",
      settings: {...currentSettings(),context_limit:262144,input_ctx:262144-getOutputCtx(),num_ctx:262144}
    })
  });

  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "create chat failed");
  return data.chat;
}

async function newChat() {
  detachGenerationView();

  try {
    const chat = await createChatOnServer();
    await refreshChatsKeepCurrent(chat.id);
    await openChat(chat.id, false);
    closeDrawer();
    setStatus("new");
  } catch (e) {
    addError("새 채팅 생성 실패:\n" + e);
  }
}

async function openChat(id, rerenderList = true) {
  const revision = ++chatOpenRevision;
  detachGenerationView();
  try {
    const res = await fetch('/chat_session?id=' + encodeURIComponent(id), {cache:'no-store'});
    const data = await res.json();
    if (revision !== chatOpenRevision) return;
    if (!res.ok) throw new Error(data.error || 'open chat failed');
    currentChatId = data.chat.id;
    clearPendingAttachments();
    messages = (data.chat.messages || []).map(normalizeMessage);
    if (messages.at(-1)?.role === 'assistant') messages.at(-1).generationState = data.generation?.state;
    currentRuntimeStats = data.chat.runtime_stats || {last_inference_seconds:null, context_tokens:null};
    renderGpuStatus();
    if (data.chat.model) restoreModelSelection(data.chat.model);
    applySettings(data.chat.settings);
    await thinkingReady;
    if (revision !== chatOpenRevision) return;
    safeLocalStorageSet(LAST_CHAT_KEY, currentChatId);
    updateHeader(data.chat);
    render();
    if (rerenderList) await refreshChatsKeepCurrent();
    if (revision !== chatOpenRevision) return;
    if (data.generation?.active) {
      void watchChatGeneration(currentChatId, {...data.generation, chat:data.chat});
    } else {
      setStatus(['failed','interrupted'].includes(data.generation?.state) ? '생성 오류 · 저장된 응답 확인' : 'ready');
    }
  } catch (error) {
    if (revision !== chatOpenRevision) return;
    setStatus('open error');
    addError('채팅 열기 실패:\n' + error);
  }
}

async function renameChatById(id, currentName) {
  if (!id) return;
  const proposed = prompt("새 채팅 이름", currentName || "새 채팅");
  if (proposed === null) return;
  const title = proposed.trim();
  if (!title) {
    addError("채팅 이름은 비워둘 수 없다.");
    return;
  }

  try {
    const res = await fetch("/rename_chat", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({id, title})
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "rename failed");
    await refreshChatsKeepCurrent();
    if (data.chat && id === currentChatId) updateHeader(data.chat);
  } catch (e) {
    addError("채팅 이름 변경 실패:\n" + e);
  }
}

async function deleteChatById(id) {
  if (!id) return;

  const ok = confirm("이 채팅을 삭제할까?");
  if (!ok) return;

  try {
    const res = await fetch("/chat_session?id=" + encodeURIComponent(id), {
      method: "DELETE"
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "delete failed");

    if (id === currentChatId) {
      currentChatId = null;
      messages = [];
    }

    await loadChats();
  } catch (e) {
    addError("채팅 삭제 실패:\n" + e);
  }
}

async function saveCurrentChat() {
  if (!currentChatId) return;

  try {
    const res = await fetch("/save_chat", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        id: currentChatId,
        model: modelSelect.value || "",
        messages: messages,
        settings: currentSettings(), settings_only: isSending
      })
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "save failed");

    if (data.chat) {
      updateHeader(data.chat);
    }
  } catch (e) {
    setStatus("save error");
    addError("저장 실패:\n" + e);
  }
}

function composerBaseHeight() {
  return window.matchMedia("(max-width: 640px)").matches ? 44 : 54;
}

function autoGrowTextarea() {
  const base = composerBaseHeight();
  inputEl.style.height = base + "px";
  const target = Math.max(base, Math.min(inputEl.scrollHeight, 190));
  inputEl.style.height = target + "px";
}

function formatFileSize(bytes) {
  const n = Number(bytes) || 0;
  if (n < 1024) return `${n}B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)}KB`;
  return `${(n / (1024 * 1024)).toFixed(1)}MB`;
}

function openAttachmentPicker() {
  if (isSending) return;
  attachmentInput.click();
}

function renderPendingAttachments() {
  pendingAttachmentsEl.innerHTML = "";
  pendingAttachmentsEl.classList.toggle("visible", pendingAttachments.length > 0);

  pendingAttachments.forEach((file, index) => {
    const chip = document.createElement("span");
    chip.className = "attachment-chip";

    const name = document.createElement("span");
    name.className = "attachment-chip-name";
    name.textContent = `${file.name} · ${formatFileSize(file.size)}`;

    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "attachment-chip-remove";
    remove.textContent = "×";
    remove.title = "첨부 제거";
    remove.setAttribute("aria-label", `${file.name} 첨부 제거`);
    remove.onclick = () => {
      if (isSending) return;
      pendingAttachments.splice(index, 1);
      renderPendingAttachments();
    };

    chip.appendChild(name);
    chip.appendChild(remove);
    pendingAttachmentsEl.appendChild(chip);
  });
}

function documentPreview(att, chatId) {
  const details = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = att.name || "첨부 문서";
  const body = document.createElement("div");
  details.append(summary, body);
  details.addEventListener("toggle", async () => {
    if (!details.open || body.dataset.loaded || body.dataset.loading) return;
    body.dataset.loading = "1";
    body.textContent = "문서를 읽는 중…";
    try {
      const query = new URLSearchParams({chat_id: chatId, id: att.id});
      const response = await fetch("/attachment/document?" + query);
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "문서를 읽지 못했습니다.");
      const fragment = document.createDocumentFragment();
      for (const part of data.parts) {
        if (part.type === "text") {
          const text = document.createElement("div");
          text.style.whiteSpace = "pre-wrap";
          text.textContent = part.text;
          fragment.append(text);
        } else {
          const image = document.createElement("img");
          image.alt = "문서에 포함된 그림";
          image.loading = "lazy";
          image.style.cssText = "display:block;max-width:100%;height:auto";
          image.src = part.image_url.url;
          fragment.append(image);
        }
      }
      body.replaceChildren(fragment);
      body.dataset.loaded = "1";
    } catch (error) {
      body.textContent = error.message;
    } finally {
      delete body.dataset.loading;
    }
  });
  return details;
}

function clearPendingAttachments() {
  pendingAttachments = [];
  attachmentInput.value = "";
  renderPendingAttachments();
}

function addPendingFiles(fileList) {
  if (isSending) return;
  const selected = Array.from(fileList || []);
  if (!selected.length) return;

  for (const file of selected) {
    if (file.size > MAX_ATTACHMENT_BYTES) {
      addError(`${file.name}: 파일 크기는 25MB 이하여야 한다.`);
      continue;
    }
    pendingAttachments.push(file);
  }
  renderPendingAttachments();
}

attachmentInput.addEventListener("change", () => {
  const selected = Array.from(attachmentInput.files || []);
  attachmentInput.value = "";
  addPendingFiles(selected);
});

const composerEl = document.querySelector(".composer");
if (composerEl) {
  let dragDepth = 0;
  const hasDraggedFiles = (e) => Array.from(e.dataTransfer?.types || []).includes("Files");

  composerEl.addEventListener("dragenter", (e) => {
    if (!hasDraggedFiles(e)) return;
    e.preventDefault();
    dragDepth += 1;
    if (!isSending) composerEl.classList.add("drag-over");
  });

  composerEl.addEventListener("dragover", (e) => {
    if (!hasDraggedFiles(e)) return;
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = isSending ? "none" : "copy";
    if (!isSending) composerEl.classList.add("drag-over");
  });

  composerEl.addEventListener("dragleave", (e) => {
    if (!hasDraggedFiles(e)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) composerEl.classList.remove("drag-over");
  });

  composerEl.addEventListener("drop", (e) => {
    if (!hasDraggedFiles(e)) return;
    e.preventDefault();
    e.stopPropagation();
    dragDepth = 0;
    composerEl.classList.remove("drag-over");
    addPendingFiles(e.dataTransfer?.files);
    inputEl.focus();
  });
}

async function fileToBase64(file) {
  return await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = String(reader.result || "");
      const comma = result.indexOf(",");
      resolve(comma >= 0 ? result.slice(comma + 1) : result);
    };
    reader.onerror = () => reject(reader.error || new Error("file read failed"));
    reader.readAsDataURL(file);
  });
}

async function uploadAttachment(file, signal) {
  if (!currentChatId) throw new Error("채팅 ID가 없다.");
  const dataBase64 = await fileToBase64(file);
  const res = await fetch("/upload_attachment", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    signal,
    body: JSON.stringify({
      chat_id: currentChatId,
      name: file.name,
      mime: file.type || "application/octet-stream",
      size: file.size,
      data_base64: dataBase64
    })
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `upload failed: ${file.name}`);
  return data.attachment;
}

inputEl.addEventListener("input", () => { autoGrowTextarea(); refreshComposerButton(); });
window.addEventListener("resize", autoGrowTextarea);
modelSelect.addEventListener("change", async () => {
  await loadThinking(modelSelect.value);
  updateHeader(getCurrentMeta());
  await saveCurrentChat();
  await refreshChatsKeepCurrent();
});
function saveThinkingSelection() {
  updateThinkingInput();
  updateSettingsSummary();
  const selection = thinkingSelection();
  if (selection === null) return;
  thinkingPreference = selection;
  saveCurrentChat();
}
thinkingSelect.addEventListener("change", saveThinkingSelection);
thinkingEffortInput.addEventListener("input", updateSettingsSummary);
thinkingEffortInput.addEventListener("change", saveThinkingSelection);
keepScrollToggle.addEventListener("change", saveCurrentChat);
webSearchToggle.addEventListener("change", () => { updateSettingsSummary(); saveCurrentChat(); });
mathToolsToggle.addEventListener("change", saveCurrentChat);
themeSelect.addEventListener("change", () => applyTheme(themeSelect.value));
let chatCtxDirty = false;
function markChatCtxDirty() {
  if (!(modelSelect.value || "").startsWith("illama/")) return;
  chatCtxDirty = true;
  if (typeof window.__markRunSettingsDirty === "function") window.__markRunSettingsDirty("컨텍스트 변경됨 · 적용을 눌러 반영");
  else setStatus("컨텍스트 저장됨 · 실행 설정의 적용 버튼을 누르면 반영됩니다");
}
inputCtxInput.addEventListener("change", async () => {
  normalizeContextInputs();
  await saveCurrentChat();
  markChatCtxDirty();
});
numPredictInput.addEventListener("change", async () => {
  normalizeContextInputs();
  await saveCurrentChat();
  markChatCtxDirty();
});
systemPromptInput.addEventListener("input", updateSettingsSummary);
systemPromptInput.addEventListener("change", () => { updateSettingsSummary(); saveCurrentChat(); });
systemPromptInput.addEventListener("blur", () => { updateSettingsSummary(); saveCurrentChat(); });
for (const f of SAMPLING_FIELDS) {
  const el = document.getElementById(f.id);
  if (!el) continue;
  el.addEventListener("input", updateSamplingPreview);
  el.addEventListener("change", () => { updateSamplingPreview(); saveCurrentChat(); });
}
const samplingResetBtn = document.getElementById("samplingResetBtn");
if (samplingResetBtn) {
  samplingResetBtn.addEventListener("click", () => {
    applySamplingSettings({});
    updateSamplingPreview();
    saveCurrentChat();
  });
}
settingsDetails.addEventListener("toggle", saveCurrentChat);
settingsDetails.addEventListener("toggle", () => { if (settingsDetails.open) loadRunSettings(); });
modelSelect.addEventListener("change", () => loadRunSettings());
document.querySelectorAll(".ctx-presets").forEach(group => {
  group.addEventListener("click", event => {
    const btn = event.target.closest(".ctx-preset-btn");
    if (!btn) return;
    const target = document.getElementById(group.dataset.ctxTarget);
    if (!target) return;
    target.value = btn.dataset.val;
    target.dispatchEvent(new Event("change", {bubbles: true}));
  });
});

// Execution settings reload the resident model; active responses finish before applying them.
const runSettingsBox = document.getElementById("modelRunSettings");
let runSettingsTicket = 0;
async function applyChatContext() {
  const model=modelSelect.value;
  if(!model.startsWith('illama/'))return;
  try {
    const view=await runSettingsRequest({model});
    if(!view.loaded)return;
    if(isSending){setStatus('컨텍스트 저장됨 · 다음 응답에서 재적재');return;}
    await InferenceNetwork.activate('local',model,text=>setStatus(text),{num_ctx:getNumCtx()});
    setStatus('설정 적용 완료');
  } catch(error){setStatus(error.message);}
}
async function runSettingsRequest(body) {
  const response = await fetch("/api/inference-nodes/local/model-settings", {method: "POST", cache: "no-store",
    headers: {"Content-Type": "application/json", "X-Character-Chat": "1"}, body: JSON.stringify(body)});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "모델 실행 설정 요청 실패");
  return data;
}
async function loadRunSettings() {
  const model = modelSelect.value || "", ticket = ++runSettingsTicket;
  if (!model.startsWith("illama/")) { runSettingsBox.hidden = true; return; }
  try {
    const view = await runSettingsRequest({model});
    if (ticket === runSettingsTicket) renderRunSettings(view);
  } catch { if (ticket === runSettingsTicket) runSettingsBox.hidden = true; }   // DeepSeek and API models: none here
}
function renderRunSettings(view) {
  const s = view.settings || {}, own = view.saved || {};
  const row = (label, control) => { const box = document.createElement("label"); box.className = "number-row"; const t = document.createElement("span"); t.textContent = label; box.append(t, control); return box; };
  const choice = (key, values, value, first) => { const c = document.createElement("select"); c.dataset.k = key; for (const [v, label] of (first ? [["", first]] : []).concat(values.map(v => [v, v]))) { const o = document.createElement("option"); o.value = v; o.textContent = label; c.append(o); } c.value = value; return c; };
  const makeSection = (titleText, wide = false) => {
    const sec = document.createElement("div"); sec.className = "run-section";
    const h = document.createElement("div"); h.className = "run-section-title"; h.textContent = titleText;
    const grid = document.createElement("div"); grid.className = wide ? "run-fields-grid wide-fields" : "run-fields-grid";
    sec.append(h, grid);
    return {sec, grid};
  };
  const head = document.createElement("div"); head.className = "run-head";
  const title = document.createElement("strong"); title.textContent = (view.preset_settings?.distributed ? "분산 프리셋 설정 · " : "실행 설정 · ") + modelSelect.selectedOptions[0]?.textContent;
  const actions = document.createElement("div"); actions.className = "run-head-actions";
  const note = document.createElement("span"); note.className = "hint run-status-badge"; note.setAttribute("role", "status");
  note.textContent = "";
  const resetBtn = document.createElement("button"); resetBtn.type = "button"; resetBtn.className = "run-reset-btn"; resetBtn.textContent = "되돌리기"; resetBtn.disabled = !chatCtxDirty;
  const applyBtn = document.createElement("button"); applyBtn.type = "button"; applyBtn.className = "run-apply-btn"; applyBtn.textContent = "적용"; applyBtn.disabled = !chatCtxDirty;
  if (chatCtxDirty) { applyBtn.classList.add("dirty"); note.textContent = "컨텍스트 변경됨 · 적용을 눌러 반영"; }
  actions.append(note, resetBtn, applyBtn);
  head.append(title, actions);
  const parts = [head];

  const onOff = (key, value, dflt) => {
    const c = choice(key, ["on", "off"], value === false ? "off" : value === true ? "on" : "", dflt);
    c.dataset.bool = "1";
    for (const o of c.options) if (o.value) o.textContent = o.value === "on" ? "켜기" : "끄기";
    return c;
  };
  const numberControl = (key, label, min, max, step=1) => {
    const c=document.createElement('input');c.type='number';Object.assign(c,{min,max,step});c.dataset.k=key;c.value=own[key]??'';c.placeholder=String(s[key]??'기본값');
    return row(label,c);
  };

  const coreSec = makeSection("엔진 메모리 · 배치");
  coreSec.grid.append(row(view.kv_v === false ? "KV 캐시" : "KV 캐시 (K)", choice("kv-cache", view.kv_types || [], s["kv-cache"] || "int8")));
  if (!view.native && view.kv_v !== false) coreSec.grid.append(row("KV 캐시 (V)", choice("kv-cache-v", view.kv_types || [], own["kv-cache-v"] || "", "K와 같음")));
  coreSec.grid.append(numberControl('batch','배치 크기 (-b)',1,view.dspark?512:4096));
  coreSec.grid.append(numberControl('ubatch','마이크로배치 (-ub)',1,4096));
  coreSec.grid.append(row('자동 배치',onOff('batch-auto',own['batch-auto'],'모델 기본값')));
  {
    const curPm = own['prefill-mode'] || (own['prefill-async'] === false ? 'sync-chunk' : own['prefill-async'] === true ? 'async-chunk' : '');
    const pm = choice('prefill-mode', ['async-chunk', 'sync-chunk', 'layer-rotate'], curPm, '기본값 (비동기 청크 파이프라이닝)');
    const pmLabels = {
      'async-chunk': '비동기 청크 파이프라이닝',
      'sync-chunk': '동기 청크 (안정·저메모리)',
      'layer-rotate': '레이어 풀로드 로테이션 (VRAM 자동 컷오프)'
    };
    for (const o of pm.options) if (pmLabels[o.value]) o.textContent = pmLabels[o.value];
    coreSec.grid.append(row('프리필 방식', pm));
  }
  {
    const rawMt = own['moe-tier'];
    const curMt = rawMt === 'vram' || rawMt === 'dense' ? 'dense' : (rawMt === 'tier' || rawMt === 'moe' ? 'moe' : 'auto');
    const mt = choice('moe-tier', ['auto', 'moe', 'dense'], curMt);
    const mtLabels = {
      'auto': 'Auto (VRAM 용량 기준 자동 선택)',
      'moe': 'MoE (IllamaMoeTier 3티어 · VRAM·RAM·SSD)',
      'dense': 'Dense (전체 VRAM 적재 · 초과 시 오프로드)'
    };
    for (const o of mt.options) if (mtLabels[o.value]) o.textContent = mtLabels[o.value];
    coreSec.grid.append(row('가중치 관리 방식', mt));
  }
  if (!view.preset_settings?.distributed) coreSec.grid.append(numberControl('threads','CPU 스레드',1,view.dspark?1024:256));
  parts.push(coreSec.sec);

  if (view.draft || view.dspark) {
    const specSec = makeSection("추측 디코딩 (Speculative 가속)");
    if (view.draft && !view.native) specSec.grid.append(row(view.mtp ? "추측 (MTP·초안 모델 + lookup)" : "추측 (lookup)", onOff("draft", own.draft, "기본값 (켜기)")));
    if (view.dspark) specSec.grid.append(row("DSpark (lookup과 자동 선택)", onOff("dspark", own.dspark, "기본값 (끄기)")));
    if (view.draft) {
      const draft = document.createElement("input"); draft.type = "number"; draft.dataset.k = "draft-max"; Object.assign(draft, {min: 1, max: view.draft_max || 16, step: 1});
      draft.placeholder = "기본값"; draft.value = own["draft-max"] ?? "";
      specSec.grid.append(row("추측 토큰 수", draft));
    }
    parts.push(specSec.sec);
  }

  if (!view.preset_settings?.distributed) {
    const modSec = makeSection("보조 모듈 · 비전 · 전문가 랭크", true);
    for (const [kind,label] of [['mtp','MTP 모듈'],['mmproj','이미지 모듈'],['engram','Engram 모듈'],['rank','전문가 랭크']]) {
      if(!Array.isArray(view.modules?.[kind]))continue;
      const list=view.modules[kind],control=choice(kind+'-module',list.map(x=>x.id),own[kind+'-module']??view.modules['default_'+kind]??'none');
      control.prepend(new Option('없음','none'));for(const opt of control.options){const m=list.find(x=>x.id===opt.value);if(m)opt.textContent=m.label;}
      control.value=own[kind+'-module']??view.modules['default_'+kind]??'none';modSec.grid.append(row(label,control));
    }
    if(view.modules?.mmproj_devices?.length)modSec.grid.append(row('이미지 인코딩',choice('mmproj-device',view.modules.mmproj_devices,own['mmproj-device']??view.modules.default_mmproj_device??'cuda')));
    if(view.modules?.mmproj_load_modes?.length){const c=choice('mmproj-load-mode',view.modules.mmproj_load_modes,own['mmproj-load-mode']??view.modules.default_mmproj_load_mode??'sequential');for(const o of c.options)o.textContent=o.value==='resident'?'이미지 인코더·본체 함께 적재':'이미지 처리·언로드 후 본체 적재';modSec.grid.append(row('이미지 적재 방식',c));}
    if (modSec.grid.children.length) parts.push(modSec.sec);
  } else if (view.modules) {
    const modSec = makeSection("보조 모듈 · 비전 (담당 PC 자동 감지)", true);
    const makeDistSelect = (list, currentVal, attrName, attrVal) => {
      const c = document.createElement("select");
      c.setAttribute(attrName, attrVal);
      c.append(new Option("없음", "none"));
      for (const item of (list || [])) {
        c.append(new Option(item.label || item.id, item.id));
      }
      c.value = currentVal || "none";
      return c;
    };
    if (view.modules.mtp_target) {
      const t = view.modules.mtp_target;
      const tag = `${t.pc_name} · ${t.layer_label}${t.offline ? ' · 오프라인' : ''}`;
      const c = makeDistSelect(view.modules.mtp, view.modules.current_mtp_id ?? view.modules.default_mtp ?? 'none', "data-dist-mod", "mtp");
      if (t.offline) c.disabled = true;
      modSec.grid.append(row(`MTP 모듈 (${tag})`, c));
    }
    if (view.modules.mmproj_target) {
      const t = view.modules.mmproj_target;
      const tag = `${t.pc_name} · ${t.layer_label}${t.offline ? ' · 오프라인' : ''}`;
      const c = makeDistSelect(view.modules.mmproj, view.modules.current_mmproj_id ?? view.modules.default_mmproj ?? 'none', "data-dist-mod", "mmproj");
      if (t.offline) c.disabled = true;
      modSec.grid.append(row(`이미지 모듈 (${tag})`, c));
    }
    if (Array.isArray(view.modules.engram_targets)) {
      for (const t of view.modules.engram_targets) {
        const tag = `${t.pc_name} · ${t.layer_label}${t.offline ? ' · 오프라인' : ''}`;
        const c = makeDistSelect(t.options, t.current ?? 'none', "data-dist-engram", t.pc);
        if (t.offline) c.disabled = true;
        modSec.grid.append(row(`Engram 모듈 (${tag})`, c));
      }
    }
    if (Array.isArray(view.modules.rank_targets)) {
      for (const t of view.modules.rank_targets) {
        const tag = `${t.pc_name} · ${t.layer_label}${t.offline ? ' · 오프라인' : ''}`;
        const c = makeDistSelect(t.options, t.current ?? 'auto', "data-dist-rank", t.pc);
        if (t.offline) c.disabled = true;
        modSec.grid.append(row(`전문가 랭크 (${tag})`, c));
      }
    }
    if (view.modules.mmproj_devices?.length) {
      modSec.grid.append(row('이미지 인코딩', choice('mmproj-device', view.modules.mmproj_devices, own['mmproj-device'] ?? view.modules.default_mmproj_device ?? 'cuda')));
    }
    if (view.modules.mmproj_load_modes?.length) {
      const c = choice('mmproj-load-mode', view.modules.mmproj_load_modes, own['mmproj-load-mode'] ?? view.modules.default_mmproj_load_mode ?? 'sequential');
      for (const o of c.options) o.textContent = o.value === 'resident' ? '이미지 인코더·본체 함께 적재' : '이미지 처리·언로드 후 본체 적재';
      modSec.grid.append(row('이미지 적재 방식', c));
    }
    if (modSec.grid.children.length) parts.push(modSec.sec);
  }

  // PC · 구간별 실행 설정은 PC·모델 관리 > 상태·메모리 상단 PC 목록으로 통합되었습니다.
  // Explicit Apply button: edit multiple settings freely without triggering immediate model reloads.
  let formDirty = false;
  const setDirty = (msg) => {
    formDirty = true;
    applyBtn.disabled = false;
    applyBtn.classList.add("dirty");
    resetBtn.disabled = false;
    if (!save.busy) note.textContent = msg || "변경됨 · 적용을 눌러 반영";
  };
  window.__markRunSettingsDirty = (msg) => setDirty(msg);
  const save = async () => {
    const settings = {...own};
    if(view.preset_settings?.distributed){for(const kind of ['mtp','mmproj','engram','rank'])delete settings[kind+'-module'];delete settings['stage-settings'];}
    for (const el of runSettingsBox.querySelectorAll("[data-k]")) {
      if(el.dataset.scope){const field=el.dataset.scope,id=el.dataset.group;settings[field]=JSON.parse(JSON.stringify(settings[field]||{}));const value=settings[field][id]||{};if(el.value==='')delete value[el.dataset.k];else value[el.dataset.k]=Number(el.value);if(Object.keys(value).length)settings[field][id]=value;else delete settings[field][id];if(!Object.keys(settings[field]).length)delete settings[field];continue;}
      if (el.value === "") delete settings[el.dataset.k];
      else if (el.dataset.bool) settings[el.dataset.k] = el.value === "on";
      else settings[el.dataset.k] = el.type === "number" ? Number(el.value) : el.value;
    }
    if (view.preset_settings?.distributed) {
      const distMods = {};
      for (const el of runSettingsBox.querySelectorAll("[data-dist-mod]")) {
        if (!el.disabled) distMods[el.dataset.distMod] = el.value;
      }
      const engramMap = {};
      for (const el of runSettingsBox.querySelectorAll("[data-dist-engram]")) {
        if (!el.disabled) engramMap[el.dataset.distEngram] = el.value;
      }
      if (Object.keys(engramMap).length) distMods.engram = engramMap;
      const rankMap = {};
      for (const el of runSettingsBox.querySelectorAll("[data-dist-rank]")) {
        if (!el.disabled) rankMap[el.dataset.distRank] = el.value;
      }
      if (Object.keys(rankMap).length) distMods.rank = rankMap;
      if (Object.keys(distMods).length) settings.distributed_modules = distMods;
    }
    if (save.busy) return;
    save.busy = true;
    const controls=[...runSettingsBox.querySelectorAll('[data-k],[data-dist-mod],[data-dist-engram],[data-dist-rank]')];
    const wasDisabled = controls.map(el => el.disabled);
    controls.forEach(el=>el.disabled=true);
    applyBtn.disabled = true; resetBtn.disabled = true;
    note.textContent = "저장 중…";
    try {
      const ctxWasDirty = chatCtxDirty;
      let result = {reload: false, reload_pending: false, module_error: null};
      if (formDirty) {
        result = await runSettingsRequest({model:"illama/"+view.model,settings,defer_reload:true});
      }
      if(result.reload) {
        note.textContent="설정 적용 중 · 모델 재적재…";
        const deadline=Date.now()+1100000;
        while(true) {
          const state=await api('/api/inference-nodes/local/select');
          if(!state.operation) {if(!state.ready)throw new Error(state.error||'모델 재적재 실패');break;}
          if(Date.now()>deadline)throw new Error('재적재 대기 시간이 초과되었습니다.');
          await new Promise(resolve=>setTimeout(resolve,600));
        }
      }
      if (ctxWasDirty) {
        chatCtxDirty = false;
        if (!result.reload) await applyChatContext();
      }
      formDirty = false;
      if(modelSelect.value!=="illama/"+view.model)return;
      renderRunSettings(await runSettingsRequest({model:"illama/"+view.model}));
      runSettingsBox.querySelector('[role=status]').textContent=result.module_error?
        result.module_error:result.reload_pending?
        '저장됨 · 다음 응답에서 재적재':(result.reload||ctxWasDirty)?'저장 및 모델 재적재 완료':'저장됨';
    } catch(error) {note.textContent=error.message; applyBtn.disabled=false; resetBtn.disabled=false;}
    finally {save.busy=false;controls.forEach((el,i)=>el.disabled=wasDisabled[i]);}
  };
  applyBtn.onclick = () => { if (!save.busy && (formDirty || chatCtxDirty)) save(); };
  resetBtn.onclick = () => { if (!save.busy) { chatCtxDirty = false; renderRunSettings(view); } };
  const onEdit = event => { if (event.target.matches("[data-k],[data-dist-mod],[data-dist-engram],[data-dist-rank]")) setDirty("변경됨 · 적용을 눌러 반영"); };
  runSettingsBox.oninput = onEdit;
  runSettingsBox.onchange = onEdit;
  runSettingsBox.replaceChildren(...parts); runSettingsBox.hidden = false;
}

editOverlay.addEventListener("click", function(e) {
  if (e.target === editOverlay) closeEditModal();
});

inputEl.addEventListener("keydown", function(e) {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229 && !isMobile()) {
    e.preventDefault();
    if (isSending) { if (canSendLive()) void sendLiveInput(); }
    else sendMessage();
  }
});

function isMobile() {
  return /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
}

function compactMessagesForOllama() {
  return messages.map(m => ({
    role: m.role,
    content: m.content || "",
    ...(m.role === "assistant" && !m.content?.trim() && m.thinking ? {thinking:m.thinking} : {}),
    live_inputs: m.live_inputs || [],
    math_artifacts: m.math_artifacts || [], math_tool_results: m.math_tool_results || [],
    attachments: Array.isArray(m.attachments) ? m.attachments : []
  }));
}

function setSending(value) {
  isSending = value;
  if (!value) livePhase = false;
  refreshComposerButton();
  attachBtn.disabled = value;
}

const liveDrafts = new Map();
let livePhase = false;
function canSendLive() {
  return isSending && livePhase && currentGenerationId && inputEl.value.trim();
}
function refreshComposerButton() {
  const sending = !isSending || canSendLive();
  sendStopBtn.classList.toggle('running',!sending);
  sendStopBtn.classList.toggle('primary',!!sending);
  sendStopBtn.textContent = sending ? '↑' : '■';
  sendStopBtn.title = sending ? (isSending ? '추론 중 메시지 보내기' : '보내기') : '중지';
  sendStopBtn.setAttribute('aria-label',sendStopBtn.title);
}
async function sendLiveInput() {
  if (!canSendLive()) return;
  const job = currentGenerationId, chat = currentChatId, text = inputEl.value;
  let draft=liveDrafts.get(job);
  if (draft?.busy || draft?.accepted) {
    setStatus('이전 입력을 반영 중입니다.');
    return;
  }
  if (!draft || draft.text!==text) {
    const id=Array.from(crypto.getRandomValues(new Uint8Array(16)),x=>x.toString(16).padStart(2,'0')).join('');
    draft={id,text}; liveDrafts.set(job,draft);
  }
  draft.busy=true;
  try {
    const res=await fetch('/chat_input',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({chat_id:chat,generation_id:job,id:draft.id,text})});
    const data=await res.json();
    if (!res.ok || data.state==='missed') {
      liveDrafts.delete(job);
      throw new Error(data.error || '사고가 끝나 입력을 전달하지 못했습니다.');
    }
    draft.accepted=true;
    if (job===currentGenerationId) setStatus('추론 중 입력 반영 대기');
  } catch (error) {
    if (chat===currentChatId) addError(error.message);
  } finally { draft.busy=false; }
}
function observeLiveInput(generation) {
  livePhase = generation.live_input_open === true;
  const draft=liveDrafts.get(generation.id);
  if (!draft) return;
  const note=generation.live_inputs?.find(x=>x.id===draft.id);
  if (note?.state==='applied') {
    if (inputEl.value===draft.text) { inputEl.value=''; autoGrowTextarea(); }
    liveDrafts.delete(generation.id);
  } else if (note?.state==='missed' || !generation.active) {
    liveDrafts.delete(generation.id);
    addError('사고가 끝나 입력을 전달하지 못했습니다. 작성한 글은 입력창에 남습니다.');
  }
}
function handleSendStop() {
  if (canSendLive()) void sendLiveInput();
  else if (isSending) abortRequest();
  else sendMessage();
}

let currentGenerationId = null;
let currentGenerationRequestId = null;
let chatOpenRevision = 0;

function detachGenerationView() {
  const controller = currentController;
  currentController = null;
  currentGenerationId = null;
  currentGenerationRequestId = null;
  if (controller) controller.abort(); // Detach this view, not the server-owned job.
  setSending(false);
}

function generationDelay(ms, signal) {
  return new Promise(resolve => {
    if (signal.aborted) return resolve();
    const done = () => { clearTimeout(timer); signal.removeEventListener('abort', done); resolve(); };
    const timer = setTimeout(done, ms);
    signal.addEventListener('abort', done, {once:true});
  });
}

async function watchChatGeneration(chatId, first, controller = new AbortController()) {
  currentController = controller;
  const isCurrent = () => currentChatId === chatId && currentController === controller && !controller.signal.aborted;
  let generation = first;
  try {
    while (isCurrent()) {
      try {
        if (!generation) {
          const res = await fetch('/chat_generation?chat_id=' + encodeURIComponent(chatId), {cache:'no-store', signal:controller.signal});
          const data = await res.json();
          if (!res.ok) throw new Error(data.error || '생성 상태 조회 실패');
          generation = data.generation;
        }
        if (!isCurrent()) return;
        currentGenerationId = generation.id || null;
        currentGenerationRequestId = generation.request_id || null;
        observeLiveInput(generation);
        applyGenerationView(generation);
        setSending(!!generation.active);
        if (!generation.active) {
          setStatus(generation.state === 'cancelled' ? '중지됨' :
                    ['failed','interrupted'].includes(generation.state) ? '생성 오류' : 'ready');
          if (generation.error && generation.state !== 'cancelled') addError(generation.error);
          await refreshChatsKeepCurrent();
          return;
        }
        setStatus(generation.cancel_requested ? '생성 중지 중…' :
                  generation.state === 'queued' ? '서버에서 생성 대기 중' :
                  generation.progress?.phase === 'math_tool' ? '수학 도구 실행 중 · ' + (generation.progress.tool || '') :
                  generation.progress?.phase === 'tool_model' ? '도구 결과로 답변 작성 중' :
                  InferenceNetwork.phaseLabel(generation.progress || {phase:'inferencing'}));
        generation = null;
        await generationDelay(650, controller.signal);
      } catch (error) {
        if (!isCurrent() || error.name === 'AbortError') return;
        setStatus('서버 상태 재연결 중…');
        generation = null;
        await generationDelay(1500, controller.signal);
      }
    }
  } finally {
    if (currentController === controller) {
      currentController = null;
      currentGenerationId = null;
      currentGenerationRequestId = null;
      setSending(false);
    }
  }
}

async function resumeChatGeneration(chatId) {
  try {
    const res = await fetch('/chat_generation?chat_id=' + encodeURIComponent(chatId), {cache:'no-store'});
    const data = await res.json();
    if (res.ok && chatId === currentChatId && !isSending && data.generation?.active) {
      void watchChatGeneration(chatId, data.generation);
    }
  } catch (_) { /* pageshow/online will retry without re-submitting a prompt. */ }
}

async function abortRequest() {
  if (!currentGenerationId && !currentGenerationRequestId) {
    currentController?.abort(); // Attachment upload, before a generation was submitted.
    setStatus('중지됨');
    return;
  }
  const chatId = currentChatId;
  try {
    const res = await fetch('/chat_cancel', {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({chat_id:chatId, generation_id:currentGenerationId, request_id:currentGenerationRequestId})});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || '중지 요청 실패');
    if (chatId === currentChatId) setStatus('생성 중지 중…');
  } catch (error) {
    if (chatId === currentChatId) addError('서버에 중지 요청을 전달하지 못했습니다. 연결 복구 후 다시 중지하십시오.\n' + error);
  }
}

async function generateAssistantFromCurrentHistory(extra = {}) {
  if (isSending) return;
  const model = modelSelect.value;
  if (!model) { addError('모델을 선택할 수 없습니다.'); return; }
  if (!currentChatId) {
    const chat = await createChatOnServer();
    currentChatId = chat.id;
    safeLocalStorageSet(LAST_CHAT_KEY, currentChatId);
  }
  const chatId = currentChatId;
  const controller = new AbortController();
  const requestId = typeof crypto.randomUUID === 'function' ? crypto.randomUUID() : Date.now().toString(36) + '-' + Math.random().toString(36).slice(2);
  currentController = controller;
  currentGenerationRequestId = requestId;
  setSending(true);
  setStatus('서버에서 생성 준비 중…');
  const isCurrent = () => currentChatId === chatId && currentController === controller && !controller.signal.aborted;
  try {
    await thinkingReady;
    if (!isCurrent() || modelSelect.value !== model || !validateThinkingInput()) return;
    thinkingPreference = thinkingSelection();
    const outputCtx = getOutputCtx();
    const body = {
      chat_id:chatId, request_id:requestId, background:true, stream:true, model, tps_limit:window.savedDecodeLimit(),
      messages:compactMessagesForOllama(), thinking_selection:thinkingPreference,
      web_search:webSearchToggle.checked, math_tools:mathToolsToggle.checked, input_ctx:getInputCtx(),
      output_ctx:outputCtx, num_predict:outputCtx, num_ctx:getNumCtx(),
      system_prompt:systemPromptInput.value || '', hidden_continue:!!extra.hidden_continue,
      append_to_index:extra.append_to_index, sampling:getSamplingSettings(), settings:currentSettings()
    };
    // The server owns model preparation too; switching tabs cannot interrupt it.
    while (isCurrent()) {
      try {
        const res = await fetch('/chat', {method:'POST', headers:{'Content-Type':'application/json'},
          signal:controller.signal, body:JSON.stringify(body)});
        const data = await res.json();
        if (!isCurrent()) return;
        if (res.status === 409) {
          await watchChatGeneration(chatId, null, controller);
          return;
        }
        if (!res.ok) { addError(data.error || '생성을 시작하지 못했습니다.'); setStatus('생성 오류'); return; }
        await watchChatGeneration(chatId, data.generation, controller);
        return;
      } catch (error) {
        if (!isCurrent() || error.name === 'AbortError') return;
        // A lost POST acknowledgement is retried with the same idempotency key.
        setStatus('서버 연결 재시도 중…');
        await generationDelay(1500, controller.signal);
      }
    }
  } finally {
    if (currentController === controller) {
      currentController = null;
      currentGenerationId = null;
      currentGenerationRequestId = null;
      setSending(false);
    }
  }
}

window.addEventListener('pagehide', detachGenerationView);
window.addEventListener('pageshow', () => { if (currentChatId && !isSending) void resumeChatGeneration(currentChatId); });
window.addEventListener('online', () => { if (currentChatId && !isSending) void resumeChatGeneration(currentChatId); });
document.addEventListener('visibilitychange', () => {
  if (!document.hidden && currentChatId && !isSending) void resumeChatGeneration(currentChatId);
});


async function continueFromAssistant(index) {
  if (isSending || !validateThinkingInput()) return;

  const target = messages[index];
  if (!target || target.role !== "assistant") return;

  const chatId = currentChatId, revision = chatOpenRevision;
  messages = messages.slice(0, index + 1);

  render();
  await saveCurrentChat();
  if (chatId !== currentChatId || revision !== chatOpenRevision || isSending) return;
  await generateAssistantFromCurrentHistory({
    hidden_continue: true,
    append_to_index: index
  });
}

async function rewindAssistant(index) {
  if (isSending || !validateThinkingInput()) return;

  const target = messages[index];
  if (!target || target.role !== "assistant") return;

  messages = messages.slice(0, index);
  render();
  await saveCurrentChat();
  await generateAssistantFromCurrentHistory();
}

async function readChatResponse(res, onEvent) {
  if (!res.ok || !(res.headers.get("Content-Type") || "").includes("application/x-ndjson")) {
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "request failed");
    return data;
  }
  if (!res.body) throw new Error("실시간 응답을 읽을 수 없습니다.");
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let completed = null;
  function receive(line) {
    if (!line.trim()) return;
    const event = JSON.parse(line);
    if (event.type === "error") throw new Error(event.error || "request failed");
    if (event.type === "done") completed = event;
    else onEvent(event);
  }
  try {
    while (!completed) {
      const {value, done} = await reader.read();
      buffer += done ? decoder.decode() : decoder.decode(value, {stream: true});
      let newline;
      while ((newline = buffer.indexOf("\n")) !== -1) {
        const line = buffer.slice(0, newline);
        buffer = buffer.slice(newline + 1);
        receive(line);
      }
      if (done) {
        if (buffer.trim()) receive(buffer);
        if (!completed) throw new Error("응답이 완료되기 전에 연결이 종료되었습니다.");
        break;
      }
    }
    return completed;
  } finally {
    try { await reader.cancel(); } catch (e) {}
    reader.releaseLock();
  }
}

function updateStreamingMessage(index) {
  const message = messages[index];
  const row = chatEl.querySelector('.msg[data-index="' + index + '"]');
  if (!message || !row) return;
  const position = captureChatScroll();
  const body = row.querySelector(".message-body");
  if (body) LLMMath.render(body, message.content || "", message.math_artifacts || [], currentChatId, message.math_tool_results || [], true);
  showThought(row,message);
  const metrics = row.querySelector('.message-metrics');
  if (metrics) window.renderDecodeMetrics(metrics,message,index===messages.length-1);
  restoreChatScroll(position);
}

async function refreshChatsKeepCurrent(preferredId) {
  try {
    const res = await fetch("/chats");
    const data = await res.json();
    if (!res.ok) return;

    chatMetas = data.chats || [];
    if (preferredId) currentChatId = preferredId;
    renderChatList();
    updateHeader(getCurrentMeta());
  } catch (e) {}
}

async function boot() {
  initTheme();
  render();
  renderPendingAttachments();
  autoGrowTextarea();
  normalizeContextInputs();
  startGpuMonitor();
  await loadModels();
  await loadChats();
  loadRunSettings();
}

async function initLocalConnections() {
  const api = async (path,method='GET',body) => {
    const response = await fetch(path,{method,headers:{'Content-Type':'application/json','X-Character-Chat':'1','X-API-Settings':'1'},body:body===undefined?undefined:JSON.stringify(body),cache:'no-store'});
    const data = await response.json();
    if(!response.ok)throw new Error(data.error||'연결 요청 실패');
    return data;
  };
  InferenceNetwork.init({presetName,localEngines:['illama'],modelOnlyEngines:['illama'],api,notify:text=>setStatus(text),onChange:()=>loadModels(),onSelectModel:chooseChatModel,getLoadOptions:()=>({num_ctx:getNumCtx(),num_predict:getNumPredict()})});
  BoundedSelect.watch("#thinkingSelect,#modelSelect,#local-runtime-model,#connection-picker,#api-chat-model");
  // This standalone app manages this PC and API providers, without a remote-node store.
  document.querySelector('#connection-kind option[value="pc"]')?.remove();
  document.querySelector('#connection-kind').value='api';
  document.querySelector('[data-inference-settings]').onclick=async()=>{
    try{
      const rows=await InferenceNetwork.connections(true);
      const connection=modelSelect.value.startsWith('api/')?InferenceNetwork.connectionFor('local',modelSelect.value):(rows.find(row=>row.id.startsWith('api:')&&row.enabled)||rows.find(row=>row.kind==='api'))?.id;
      await InferenceNetwork.openConnection(connection||'new',modelSelect.value);
    }catch(error){addError(error.message);}
  };
}
document.addEventListener('DOMContentLoaded',async()=>{await initLocalConnections();await boot();});
</script>
</body>
</html>
"""


MAX_CONTEXT = 1048576   # the chat's context upper bound (DeepSeek V4.1's); new chats default to 262,144


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def short_local_time(iso_text):
    try:
        dt = datetime.fromisoformat(iso_text.replace("Z", "+00:00")).astimezone()
        return dt.strftime("%m-%d %H:%M")
    except Exception:
        return ""


def _timestamp_token():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def _safe_chat_filename(chat_id):
    chat_id = str(chat_id or "")
    if chat_id and len(chat_id) <= 128 and all(c.isalnum() or c in "-_" for c in chat_id):
        return f"{chat_id}.json"
    digest = hashlib.sha256(chat_id.encode("utf-8")).hexdigest()
    return f"chat_{digest}.json"


def _empty_index():
    return {"version": STORE_VERSION, "chats": {}}


def _atomic_write_json(path, data, *, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            if compact:
                json.dump(data, f, ensure_ascii=False, separators=(',', ':'))
            else:
                json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass


def _read_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _chat_metadata(chat, file_name=None):
    chat_id = str(chat.get("id", "") or "")
    return {
        "id": chat_id,
        "title": str(chat.get("title", "새 채팅") or "새 채팅"),
        "created_at": chat.get("created_at", ""),
        "updated_at": chat.get("updated_at", ""),
        "model": str(chat.get("model", "") or ""),
        "custom_title": bool(chat.get("custom_title", False)),
        "runtime_stats": chat.get("runtime_stats") if isinstance(chat.get("runtime_stats"), dict) else {},
        "file": file_name or _safe_chat_filename(chat_id)
    }


def _normalize_index(data):
    if not isinstance(data, dict):
        raise ValueError("invalid chats index")

    raw_chats = data.get("chats", {})
    if isinstance(raw_chats, list):
        # 혹시 중간 개발 버전의 list 형식 인덱스가 남아 있어도 읽는다.
        raw_chats = {str(c.get("id")): c for c in raw_chats if isinstance(c, dict) and c.get("id")}
    if not isinstance(raw_chats, dict):
        raise ValueError("invalid chats index entries")

    normalized = _empty_index()
    for key, meta in raw_chats.items():
        if not isinstance(meta, dict):
            continue
        chat_id = str(meta.get("id", key) or key)
        if not chat_id:
            continue
        entry = {
            "id": chat_id,
            "title": str(meta.get("title", "새 채팅") or "새 채팅"),
            "created_at": meta.get("created_at", ""),
            "updated_at": meta.get("updated_at", ""),
            "model": str(meta.get("model", "") or ""),
            "custom_title": bool(meta.get("custom_title", False)),
            "runtime_stats": meta.get("runtime_stats") if isinstance(meta.get("runtime_stats"), dict) else {},
            "file": str(meta.get("file", "") or _safe_chat_filename(chat_id))
        }
        # 인덱스에서 임의 경로를 참조하지 못하게 파일명만 허용한다.
        entry["file"] = Path(entry["file"]).name
        normalized["chats"][chat_id] = entry
    return normalized


def _archive_file(path, label):
    path = Path(path)
    if not path.exists():
        return None
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    target = BACKUP_DIR / f"{label}_{_timestamp_token()}.json"
    os.replace(path, target)
    return target


def _rebuild_index_from_chat_files():
    index = _empty_index()
    CHATS_DIR.mkdir(parents=True, exist_ok=True)
    for path in CHATS_DIR.glob("*.json"):
        try:
            chat = _read_json(path)
            if not isinstance(chat, dict) or not chat.get("id"):
                continue
            chat_id = str(chat.get("id"))
            index["chats"][chat_id] = _chat_metadata(chat, path.name)
        except Exception:
            # 한 채팅 파일의 손상이 다른 채팅 로딩까지 막지 않게 한다.
            continue
    return index


def _migrate_legacy_store():
    try:
        data = _read_json(LEGACY_CHAT_STORE_PATH)
        legacy_chats = data.get("chats", []) if isinstance(data, dict) else []
        if not isinstance(legacy_chats, list):
            raise ValueError("legacy chats.json has invalid format")
    except Exception:
        # 손상된 원본은 삭제하지 않고 백업 폴더로 격리한다.
        _archive_file(LEGACY_CHAT_STORE_PATH, "chats_legacy_broken")
        _atomic_write_json(CHAT_INDEX_PATH, _rebuild_index_from_chat_files())
        return

    index = _empty_index()
    for chat in legacy_chats:
        if not isinstance(chat, dict) or not chat.get("id"):
            continue
        chat_id = str(chat.get("id"))
        file_name = _safe_chat_filename(chat_id)
        _atomic_write_json(CHATS_DIR / file_name, chat)
        index["chats"][chat_id] = _chat_metadata(chat, file_name)

    # 모든 개별 채팅이 기록된 뒤 인덱스를 마지막에 확정한다.
    _atomic_write_json(CHAT_INDEX_PATH, index)

    # 마이그레이션 성공 후에만 기존 통합 파일을 백업 위치로 이동한다.
    _archive_file(LEGACY_CHAT_STORE_PATH, "chats_legacy_migrated")


def ensure_store():
    with STORE_LOCK:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        CHATS_DIR.mkdir(parents=True, exist_ok=True)
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)

        if CHAT_INDEX_PATH.exists():
            try:
                return _normalize_index(_read_json(CHAT_INDEX_PATH))
            except Exception:
                _archive_file(CHAT_INDEX_PATH, "chats_index_broken")
                index = _rebuild_index_from_chat_files()
                _atomic_write_json(CHAT_INDEX_PATH, index)
                return _normalize_index(index)

        if LEGACY_CHAT_STORE_PATH.exists():
            _migrate_legacy_store()
            return _read_index_unlocked()

        index = _rebuild_index_from_chat_files()
        _atomic_write_json(CHAT_INDEX_PATH, index)
        return _normalize_index(index)


def _read_index_unlocked():
    return _normalize_index(_read_json(CHAT_INDEX_PATH))


def read_store():
    """호환용: 전체 채팅을 메모리에 합쳐 반환한다. 신규 저장 경로에서는 사용하지 않는다."""
    ensure_store()
    with STORE_LOCK:
        index = _read_index_unlocked()
        chats = []
        for meta in index.get("chats", {}).values():
            path = CHATS_DIR / Path(meta.get("file", "")).name
            try:
                chat = _read_json(path)
                if isinstance(chat, dict):
                    chats.append(chat)
            except Exception:
                continue
        return {"chats": chats}


def write_store(data):
    """구형 호출 호환용. 전달된 전체 목록을 채팅별 파일 구조로 저장한다."""
    ensure_store()
    chats = data.get("chats", []) if isinstance(data, dict) else []
    if not isinstance(chats, list):
        chats = []
    with STORE_LOCK:
        index = _read_index_unlocked()
        wanted = set()
        for chat in chats:
            if not isinstance(chat, dict) or not chat.get("id"):
                continue
            chat_id = str(chat.get("id"))
            wanted.add(chat_id)
            file_name = _safe_chat_filename(chat_id)
            _atomic_write_json(CHATS_DIR / file_name, chat)
            index["chats"][chat_id] = _chat_metadata(chat, file_name)

        for chat_id in list(index["chats"]):
            if chat_id in wanted:
                continue
            meta = index["chats"].pop(chat_id)
            path = CHATS_DIR / Path(meta.get("file", _safe_chat_filename(chat_id))).name
            try:
                path.unlink()
            except FileNotFoundError:
                pass

        _atomic_write_json(CHAT_INDEX_PATH, index)


TEXT_ATTACHMENT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".json", ".jsonl", ".csv", ".tsv", ".log",
    ".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".htm", ".css", ".xml",
    ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".sql", ".sh", ".bat",
    ".ps1", ".c", ".h", ".cpp", ".hpp", ".java", ".go", ".rs", ".kt", ".swift"
}


def _safe_attachment_name(name):
    name = Path(str(name or "attachment")).name.strip() or "attachment"
    cleaned = "".join(c if c.isalnum() or c in " ._-()[]" else "_" for c in name)
    cleaned = cleaned.strip(" .") or "attachment"
    return cleaned[:180]


def _attachment_dir(chat_id):
    chat_id = str(chat_id or "")
    folder = Path(_safe_chat_filename(chat_id)).stem
    with STORE_LOCK:
        root = chat_record_root(chat_id)
        if root is not None and root != DATA_DIR:
            if not root.is_dir():
                raise OSError("이 채팅의 저장 폴더를 다시 연결하십시오.")
            return root / "attachments" / folder
        return ATTACHMENTS_DIR / folder


def _classify_attachment(name, mime):
    mime = str(mime or "").lower()
    suffix = Path(str(name or "")).suffix.lower()
    if str(name).lower().endswith(".csat.json") or suffix in {".docx", ".html", ".htm"}:
        return "document"
    if mime.startswith("image/"):
        return "image"
    if mime == "application/pdf" or suffix == ".pdf":
        return "pdf"
    if mime.startswith("text/") or suffix in TEXT_ATTACHMENT_EXTENSIONS:
        return "text"
    return "file"


def _atomic_write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass


def save_attachment(chat_id, name, mime, raw_bytes):
    if not chat_id or not get_chat(chat_id):
        raise ValueError("chat not found")
    if not isinstance(raw_bytes, (bytes, bytearray)):
        raise ValueError("invalid attachment data")
    if len(raw_bytes) > MAX_ATTACHMENT_BYTES:
        raise ValueError("attachment exceeds 25MB")

    safe_name = _safe_attachment_name(name)
    suffix = Path(safe_name).suffix[:16]
    stored_name = f"{uuid.uuid4().hex}{suffix}"
    dest = _attachment_dir(chat_id) / stored_name
    _atomic_write_bytes(dest, bytes(raw_bytes))
    guessed_mime = mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
    resolved_mime = str(mime or guessed_mime or "application/octet-stream")[:160]
    return {
        "id": uuid.uuid4().hex[:16],
        "name": safe_name,
        "mime": resolved_mime,
        "size": len(raw_bytes),
        "kind": _classify_attachment(safe_name, resolved_mime),
        "stored_name": stored_name
    }


def sanitize_attachment(att):
    if not isinstance(att, dict):
        return None
    stored_name = Path(str(att.get("stored_name", "") or "")).name
    if not stored_name:
        return None
    name = _safe_attachment_name(att.get("name", "attachment"))
    mime = str(att.get("mime", "application/octet-stream") or "application/octet-stream")[:160]
    try:
        size = max(0, int(att.get("size", 0) or 0))
    except Exception:
        size = 0
    return {
        "id": str(att.get("id", "") or "")[:64],
        "name": name,
        "mime": mime,
        "size": size,
        "kind": _classify_attachment(name, mime),
        "stored_name": stored_name
    }


def _attachment_path(chat_id, att):
    clean = sanitize_attachment(att)
    if not clean:
        return None
    path = _attachment_dir(chat_id) / clean["stored_name"]
    try:
        resolved = path.resolve()
        root = _attachment_dir(chat_id).resolve()
        if root not in resolved.parents:
            return None
    except Exception:
        return None
    return path


def _read_text_attachment(path, max_chars=180000):
    raw = path.read_bytes()
    if len(raw) > 2 * 1024 * 1024:
        raw = raw[:2 * 1024 * 1024]
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        text = raw.decode("utf-16", errors="replace")
    else:
        text = raw.decode("utf-8", errors="replace")
    if len(text) > max_chars:
        text = text[:max_chars] + "\n[첨부 파일 내용이 길어 이후 부분은 생략됨]"
    return text


def _read_pdf_attachment(path, max_chars=180000):
    try:
        from pypdf import PdfReader
    except Exception:
        try:
            from PyPDF2 import PdfReader
        except Exception:
            return None
    try:
        reader = PdfReader(str(path))
        parts = []
        total = 0
        for page in reader.pages:
            text = page.extract_text() or ""
            if not text:
                continue
            remain = max_chars - total
            if remain <= 0:
                break
            parts.append(text[:remain])
            total += len(parts[-1])
        return "\n\n".join(parts)
    except Exception:
        return None


def _document_parts(path, name):
    try:
        if path.stat().st_size > MAX_ATTACHMENT_BYTES:
            raise ValueError("파일이 25 MiB를 넘습니다.")
        data = path.read_bytes()
        if name.lower().endswith(".csat.json"):
            return parse_bundle(data)
        return parse_document(name, data)
    except (OSError, ValueError) as error:
        raise ValueError(f"{name}: 문서를 읽을 수 없습니다. {error}") from error


def compact_for_ollama(messages, chat_id=None):
    compact = []
    for msg in sanitize_messages(messages):
        role = msg["role"]
        for note in msg.get('live_inputs', []):
            if note.get('mode') == 'force': continue
            compact.append({'role':'user', 'content':note['text']})
        if role not in ("user", "assistant", "system", "tool") or thought_only(msg):
            continue

        content = msg["content"]
        if role == 'assistant' and msg.get('math_tool_results'):
            content += '\n[이 답변에서 실행한 수학 도구 결과]\n' + json.dumps(msg['math_tool_results'], ensure_ascii=False)
        attachments = msg.get("attachments", [])
        has_document = any(att["kind"] == "document" for att in attachments)
        images = []
        parts = [{"type": "text", "text": content}] if content else []

        def note(text):
            parts.append({"type": "text", "text": text})

        for att in attachments:
            name = att["name"]
            path = _attachment_path(chat_id, att) if chat_id else None
            if not path or not path.is_file():
                if att["kind"] == "document":
                    raise ValueError(f"첨부 문서를 찾을 수 없습니다: {name}")
                note(f"[첨부 파일을 찾을 수 없음: {name}]")
                continue

            kind = att["kind"]
            if kind == "document":
                note(f"\n--- 첨부 파일: {name} ---\n")
                parts.extend(_document_parts(path, name))
                note("\n--- 첨부 끝 ---")
            elif kind == "image":
                try:
                    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
                    if has_document:
                        mime = mimetypes.guess_type(name)[0] or att["mime"]
                        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
                    else:
                        images.append(encoded)
                except OSError:
                    note(f"[이미지 첨부 읽기 실패: {name}]")
            elif kind == "text":
                try:
                    text = _read_text_attachment(path)
                    note(f"\n--- 첨부 파일: {name} ---\n{text}\n--- 첨부 끝 ---")
                except OSError:
                    note(f"[텍스트 첨부 읽기 실패: {name}]")
            elif kind == "pdf":
                text = _read_pdf_attachment(path)
                if text:
                    note(f"\n--- PDF 첨부: {name} ---\n{text}\n--- PDF 첨부 끝 ---")
                else:
                    note(f"[PDF 첨부: {name} — pypdf/PyPDF2가 없거나 텍스트 추출이 불가능함]")
            else:
                note(f"[첨부 파일: {name} ({att['mime']}) — 바이너리 내용은 모델에 직접 전달되지 않음]")

        if any(part["type"] == "image_url" for part in parts):
            compact.append({"role": role, "content": parts})
        else:
            text = "\n".join(part["text"] for part in parts)
            if content and len(parts) > 1:
                text = content + "\n\n" + "\n".join(part["text"] for part in parts[1:])
            item = {"role": role, "content": text}
            if images:
                item["images"] = images
            compact.append(item)
    return compact


def clean_math_artifacts(values):
    if not isinstance(values,list): return []
    return [{'id':item['id'],'title':str(item.get('title','수학 도구 결과'))[:200], 'kind':item.get('kind','plot')} for item in values[-8:] if isinstance(item,dict) and isinstance(item.get('id'),str) and re.fullmatch(r'[0-9a-f]{64}',item['id']) and item.get('kind') in ('plot','geometry')]

def clean_math_results(values):
    if not isinstance(values,list): return []
    return [item for item in values[-12:] if isinstance(item,dict) and item.get('tool') in ('calculate','plot','geometry') and len(json.dumps(item,ensure_ascii=False)) <= 16000]

def sanitize_message(msg):
    role = msg.get("role")
    if role not in ("user", "assistant", "system", "tool"):
        role = "user"

    clean = {
        "role": role,
        "content": str(msg.get("content", "") or "")
    }

    if role == "assistant":
        clean['live_inputs'] = live_entries(msg.get('live_inputs'))
        clean['math_artifacts'] = clean_math_artifacts(msg.get('math_artifacts'))
        clean['math_tool_results'] = clean_math_results(msg.get('math_tool_results'))
    if role == "assistant" and isinstance(msg.get("generation_metrics"), dict):
        clean["generation_metrics"] = sanitize_generation_metrics(msg["generation_metrics"])

    if isinstance(msg.get("thinking"), str):
        clean["thinking"] = msg.get("thinking", "")

    if isinstance(msg.get("search_results"), list):
        clean["search_results"] = [
            {
                "title": str(r.get("title", "") or ""),
                "url": str(r.get("url", "") or ""),
                "content": str(r.get("content", "") or "")
            }
            for r in msg.get("search_results", [])
            if isinstance(r, dict)
        ][:10]

    if isinstance(msg.get("attachments"), list):
        clean["attachments"] = [
            a for a in (sanitize_attachment(x) for x in msg.get("attachments", [])) if a
        ]

    return clean


def sanitize_messages(messages):
    if not isinstance(messages, list):
        return []
    cleaned = []
    for msg in messages:
        if isinstance(msg, dict):
            clean = sanitize_message(msg)
            if clean["content"].strip() or clean.get("attachments") or thought_only(clean):
                cleaned.append(clean)
    return cleaned


def reasoning_checkpoint_location(chat_id, model, messages):
    # One private file per model and input history. An edited or older branch must match its own thought.
    history = [[m['role'], m.get('content'), m.get('attachments') or [], m.get('math_tool_results') or []]
               for m in messages[:-1]]
    def digest(value):
        return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()
    path = _attachment_dir(chat_id) / 'reasoning' / (digest([model, history]) + '.json')
    return path, digest([messages[-1].get('thinking', ''), messages[-1].get('content', '')])


def make_title(messages):
    for msg in messages:
        if msg.get("role") != "user":
            continue
        if msg.get("content", "").strip():
            title = " ".join(msg["content"].strip().split())
            if len(title) > 34:
                title = title[:34] + "…"
            return title
        attachments = msg.get("attachments") if isinstance(msg.get("attachments"), list) else []
        if attachments:
            return f"첨부: {attachments[0].get('name', '파일')}"[:34]
    return "새 채팅"


def chat_storage_settings():
    try:
        selected = _read_json(DATA_DIR / "record-storage.json").get("folder", "")
    except FileNotFoundError:
        selected = ""
    return {"folder": selected, "available": bool(selected and Path(selected).is_dir())}


def external_chat_index():
    settings = chat_storage_settings()
    if not settings["available"]:
        return None, _empty_index()
    root = Path(settings["folder"])
    try:
        index = _normalize_index(_read_json(root / "chats_index.json"))
    except FileNotFoundError:
        index = _empty_index()
    for ident in index["chats"]:
        EXTERNAL_CHAT_OWNERS[ident] = root
    return root, index


def chat_record_root(chat_id):
    if chat_id in ensure_store()["chats"]:
        return DATA_DIR
    root, index = external_chat_index()
    return root if chat_id in index["chats"] else EXTERNAL_CHAT_OWNERS.get(chat_id)


def list_chats():
    with STORE_LOCK:
        index = ensure_store()
        _, external = external_chat_index()
        chats = list({**external["chats"], **index["chats"]}.values())
    for chat in chats:
        chat["model"] = local_inference().nodes.resolve_model("local", chat.get("model", ""))
    return sorted(chats, key=lambda c: c.get("updated_at", ""), reverse=True)


def get_chat(chat_id):
    if not chat_id:
        return None
    chat_id = str(chat_id)
    with STORE_LOCK:
        index = ensure_store()
        meta = index.get("chats", {}).get(chat_id)
        folder = CHATS_DIR
        if not meta:
            root, other = external_chat_index()
            meta = other["chats"].get(chat_id)
            if not meta:
                return None
            folder = root / "chats"
        path = folder / Path(meta.get("file", _safe_chat_filename(chat_id))).name
        try:
            chat = _read_json(path)
        except Exception:
            return None
        if not isinstance(chat, dict) or str(chat.get("id", "")) != chat_id:
            return None
        chat["model"] = local_inference().nodes.resolve_model("local", chat.get("model", ""))
        return chat


def save_chat(chat):
    if not isinstance(chat, dict) or not chat.get("id"):
        raise ValueError("chat id is required")
    ensure_store()
    chat_id = str(chat.get("id"))
    file_name = _safe_chat_filename(chat_id)

    with STORE_LOCK:
        index = _read_index_unlocked()
        root, external = external_chat_index()
        if chat_id in index["chats"]:
            root = None
        elif chat_id in EXTERNAL_CHAT_OWNERS and EXTERNAL_CHAT_OWNERS[chat_id] != root:
            raise OSError("이 채팅의 저장 폴더를 다시 연결하십시오.")
        folder, index_path = CHATS_DIR, CHAT_INDEX_PATH
        if root is not None:
            if not root.is_dir():
                raise OSError("채팅 저장 폴더를 다시 연결하십시오.")
            folder, index_path, index = root / "chats", root / "chats_index.json", external
        _atomic_write_json(folder / file_name, chat)
        index["chats"][chat_id] = _chat_metadata(chat, file_name)
        _atomic_write_json(index_path, index)
        if root is not None:
            EXTERNAL_CHAT_OWNERS[chat_id] = root


def create_chat(model="", settings=None):
    ts = now_iso()
    chat = {
        "id": uuid.uuid4().hex[:12],
        "title": "새 채팅",
        "custom_title": False,
        "runtime_stats": {
            "last_inference_seconds": None,
            "context_tokens": None
        },
        "created_at": ts,
        "updated_at": ts,
        "model": model or "",
        "messages": [],
        "settings": settings if isinstance(settings, dict) else {
            "thinking_selection": "default",
            "keep_scroll": True,
            "web_search": False,
            "math_tools": True,
            "input_ctx": 258048,
            "context_limit": 262144,
            "output_ctx": 4096,
            "num_predict": 4096,
            "num_ctx": 262144,
            "system_prompt": "You are an abliterated model.",
            "settings_open": False
        }
    }
    save_chat(chat)
    return chat


def delete_chat(chat_id):
    if not chat_id:
        return False
    ensure_store()
    chat_id = str(chat_id)
    with STORE_LOCK:
        index = _read_index_unlocked()
        root, index_path, folder = DATA_DIR, CHAT_INDEX_PATH, CHATS_DIR
        meta = index["chats"].pop(chat_id, None)
        if not meta:
            root, index = external_chat_index()
            meta = index["chats"].pop(chat_id, None)
            if not meta:
                return False
            index_path, folder = root / "chats_index.json", root / "chats"
        attachment_dir = _attachment_dir(chat_id)
        _atomic_write_json(index_path, index)
        path = folder / Path(meta.get("file", _safe_chat_filename(chat_id))).name
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        try:
            shutil.rmtree(attachment_dir, ignore_errors=True)
        except Exception:
            pass
        return True


def json_response(handler, payload, status=200):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def get_request_json(handler):
    length = int(handler.headers.get("Content-Length", 0))
    raw = handler.rfile.read(length)
    if not raw:
        return {}
    return json.loads(raw.decode("utf-8"))


def _backend_json(base_url, path, payload=None, timeout=600):
    from runtime_process import reject_closed_local_port
    reject_closed_local_port(base_url)
    req = urllib.request.Request(
        base_url + path,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None,
        headers={"Content-Type": "application/json"} if payload is not None else {},
        method="POST" if payload is not None else "GET"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


THINKING_REGISTRY = ThinkingRegistry(
    lambda: local_inference(),
    lambda model: {},
    API_PROVIDERS)


def _get_model_backend(path, payload=None, timeout=600):
    """Fallback transport for external API providers (local models run via illama UnifiedTransport)."""
    if path == "/api/chat" and payload and is_api_model(payload.get("model")):
        return API_PROVIDERS.chat(payload, timeout)
    if path == "/api/tags" and payload is None:
        return {"models": API_PROVIDERS.model_listing()["models"]}
    raise RuntimeError("로컬 모델은 illama 통합 컨트롤러를 통해 실행됩니다.")


def local_inference():
    global LOCAL_INFERENCE
    with LOCAL_INFERENCE_LOCK:
        if LOCAL_INFERENCE is None:
            LOCAL_INFERENCE = LocalInference(DATA_DIR, _get_model_backend, api_base=LOCAL_API_BASE)
    return LOCAL_INFERENCE


def get_ollama_json(path, payload=None, timeout=600):
    return local_inference().request(path, payload, timeout)


def stream_chat(payload, timeout=600, progress=None):
    yield from local_inference().stream(payload, _stream_model_backend, timeout, progress)


def stream_with_math_tools(payload, chat_id, enabled, timeout=600, progress=None, output_budget=None):
    invoke=lambda request: stream_chat(request,timeout=timeout,progress=progress)
    if enabled:
        yield from math_tools.stream(payload,invoke,_attachment_dir(chat_id)/'math',progress,output_budget=output_budget)
    else:
        yield from invoke(payload)

def math_chat_json(payload,chat_id,enabled,timeout=600):
    content=[];thinking=[];result={}
    with closing(stream_with_math_tools(payload,chat_id,enabled,timeout)) as chunks:
        for chunk in chunks:
            delta=chunk.get('message') or {};content.append(delta.get('content',''));thinking.append(delta.get('thinking',''))
            result.update({key:value for key,value in chunk.items() if key!='message'})
    result['message']={'content':''.join(content),'thinking':''.join(thinking)}
    return result

def _illama_stream_metadata(result):
    metadata = {}
    usage = result.get("usage") or {}
    for source, target in (("prompt_tokens", "prompt_eval_count"), ("completion_tokens", "eval_count")):
        if type(usage.get(source)) is int:
            metadata[target] = usage[source]
    timings = result.get("timings") or {}
    for source, target in (("prompt_ms", "prompt_eval_duration"), ("predicted_ms", "eval_duration")):
        if isinstance(timings.get(source), (int, float)):
            metadata[target] = int(timings[source] * 1_000_000)
    metadata.update(openai_metrics(result))
    return metadata


def _sse_events(response):
    # Parse complete SSE events; readline also preserves split UTF-8 characters.
    data_lines = []
    for raw_line in response:
        line = raw_line.decode("utf-8").rstrip("\r\n")
        if not line:
            if data_lines:
                yield "\n".join(data_lines)
                data_lines = []
        elif line.startswith(":"):
            yield None  # Forward keep-alives to detect a stopped browser request.
        elif line.startswith("data:"):
            data_lines.append(line[5:].removeprefix(" "))
    if data_lines:
        yield "\n".join(data_lines)


def _stream_model_backend(payload, timeout=600):
    """Stream external API provider responses (local models stream via illama UnifiedTransport)."""
    if is_api_model(payload.get("model")):
        yield from API_PROVIDERS.stream(payload, timeout)
        return
    raise RuntimeError("로컬 모델 스트리밍은 illama 통합 컨트롤러를 통해 실행됩니다.")


def stream_event(handler, event):
    handler.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
    handler.wfile.flush()


def ollama_web_search(query, max_results=5):
    api_key = os.environ.get("OLLAMA_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "인터넷 검색에는 PC 환경변수 OLLAMA_API_KEY가 필요하다. "
            "예: setx OLLAMA_API_KEY \"your_api_key\" 후 새 터미널에서 재실행."
        )

    payload = {
        "query": query,
        "max_results": max(1, min(int(max_results), 10))
    }

    req = urllib.request.Request(
        OLLAMA_WEB_SEARCH_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        },
        method="POST"
    )

    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    results = []
    for r in data.get("results", []):
        if isinstance(r, dict):
            results.append({
                "title": str(r.get("title", "") or ""),
                "url": str(r.get("url", "") or ""),
                "content": str(r.get("content", "") or "")
            })
    return results[:10]


def build_search_context(results):
    lines = [
        "인터넷 검색 결과가 제공된다. 최신 정보가 필요한 경우에만 참고하라.",
        "검색 결과를 사용했다면 답변 끝에 URL을 함께 밝혀라.",
        ""
    ]
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] {r.get('title', '')}")
        lines.append(f"URL: {r.get('url', '')}")
        lines.append(f"SNIPPET: {r.get('content', '')}")
        lines.append("")
    return "\n".join(lines).strip()


def find_last_user_query(messages):
    for msg in reversed(messages):
        if msg.get("role") == "user" and msg.get("content", "").strip():
            return msg["content"].strip()
    return ""


def split_think_tags(text):
    if not text:
        return "", ""

    start_tag = "<think>"
    end_tag = "</think>"

    if start_tag not in text or end_tag not in text:
        return "", text

    start = text.find(start_tag)
    end = text.find(end_tag, start + len(start_tag))

    if end == -1:
        return "", text

    thinking = text[start + len(start_tag):end].strip()
    before = text[:start].strip()
    after = text[end + len(end_tag):].strip()
    content = (before + "\n\n" + after).strip() if before and after else (before or after)

    return thinking, content


def get_gpu_stats():
    """Return NVIDIA GPU usage through nvidia-smi.

    Each GPU reports temperature, VRAM used/total, core utilization, and current board power.
    Unsupported or unavailable values are returned as None instead of failing the UI.
    """
    query = (
        "index,temperature.gpu,memory.used,memory.total,"
        "utilization.gpu,power.draw"
    )
    cmd = [
        "nvidia-smi",
        f"--query-gpu={query}",
        "--format=csv,noheader,nounits",
    ]

    creationflags = 0
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        creationflags = subprocess.CREATE_NO_WINDOW

    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=5,
        check=True,
        creationflags=creationflags,
    )

    def parse_number(value, as_int=False):
        value = str(value).strip()
        if not value or value.upper() in {"N/A", "[NOT SUPPORTED]", "NOT SUPPORTED"}:
            return None
        try:
            number = float(value)
            return int(number) if as_int else number
        except (TypeError, ValueError):
            return None

    gpus = []
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 6:
            continue

        gpus.append({
            "index": parse_number(parts[0], as_int=True),
            "temperature_gpu_c": parse_number(parts[1]),
            "memory_used_mib": parse_number(parts[2]),
            "memory_total_mib": parse_number(parts[3]),
            "utilization_gpu_percent": parse_number(parts[4]),
            "power_draw_w": parse_number(parts[5]),
        })

    return gpus


def execute_chat_generation(data, job):
    chat = copy.deepcopy(job.chat)
    job.check_cancelled()

    model = str(data.get("model", "") or chat.get("model", ""))
    model = local_inference().nodes.resolve_model("local", model)
    messages = sanitize_messages(data.get("messages", []))
    selection = data.get("thinking_selection")
    if selection is not None:
        think = selected_value(THINKING_REGISTRY.get(model), selection)
    else:
        think = data.get("think", False)
        if think is not None and not isinstance(think, (bool, str)):
            raise ValueError("사고 단계 형식이 올바르지 않습니다.")
    web_search_enabled = bool(data.get("web_search", False))
    math_tools_enabled = data.get("math_tools", (chat.get("settings") or {}).get("math_tools", True))
    if "math_tools" not in data and isinstance(data.get("settings"), dict):
        math_tools_enabled = data["settings"].get("math_tools", math_tools_enabled)
    if type(math_tools_enabled) is not bool:
        raise ValueError("도구 사용 설정은 켜기 또는 끄기여야 합니다.")
    hidden_continue = bool(data.get("hidden_continue", False))
    system_prompt = str(data.get("system_prompt", "") or "").strip()
    output_setting = data.get("num_predict", 4096)
    if hidden_continue:
        for settings in (chat.get('settings'), data.get('settings')):
            if isinstance(settings, dict):
                output_setting = settings.get('output_ctx', settings.get('num_predict', output_setting))
    try:
        output_ctx = int(data.get("output_ctx", output_setting))
    except Exception:
        output_ctx = 4096
    output_ctx = max(128, min(output_ctx, MAX_CONTEXT - 1024))

    legacy_total_ctx = data.get("num_ctx", 16384)
    try:
        default_input_ctx = max(1024, int(legacy_total_ctx) - output_ctx)
    except Exception:
        default_input_ctx = 12288

    try:
        input_ctx = int(data.get("input_ctx", default_input_ctx))
    except Exception:
        input_ctx = default_input_ctx

    # Ollama의 num_ctx는 입력과 출력이 함께 사용하는 전체 컨텍스트다.
    input_ctx = max(1024, min(input_ctx, MAX_CONTEXT - output_ctx))
    num_predict = output_ctx
    num_ctx = input_ctx + output_ctx

    if not model:
        raise ValueError("model is required")

    if not messages:
        raise ValueError("messages must be a non-empty list")

    job.configure(chat, messages, model)
    messages = job.messages
    target = messages[-1]
    native_reasoning = model.startswith('illama/')
    continuing_thought = hidden_continue and data.get('append_to_index') == len(messages) - 1 and thought_only(target)
    resume_reasoning = continuing_thought and native_reasoning
    search_results = []
    ollama_messages = compact_for_ollama(messages[:-1] if resume_reasoning else messages, chat_id=chat.get("id"))

    if continuing_thought:
        search_results = target.get('search_results') or []
    elif web_search_enabled:
        query = find_last_user_query(messages)
        if query:
            search_results = ollama_web_search(query, max_results=5)
    if search_results:
        search_context = build_search_context(search_results)
        ollama_messages = [
            {"role": "system", "content": (
                "사용자가 인터넷 검색을 허용했다. 다음 검색 결과를 최신 정보 참고용으로 사용할 수 있다. "
                "검색 결과를 사용한 경우 URL을 답변에 포함하라."
            )},
            {"role": "user", "content": search_context}
        ] + ollama_messages

    if resume_reasoning:
        ollama_messages.append({'role': 'assistant', 'content': target.get('content', ''),
                                'reasoning_content': target['thinking']})
    elif continuing_thought:
        ollama_messages.append({'role': 'user', 'content': '앞 질문에 대해 작성하다 멈춘 사고 기록입니다. '
                                '마지막 지점부터 작업을 이어서 답변해 주세요.\n\n' + target['thinking']})
    elif hidden_continue:
        ollama_messages = ollama_messages + [
            {
                "role": "user",
                "content": (
                    "CONTINUE THE PREVIOUS ASSISTANT MESSAGE. "
                    "Do not restart the scene. Do not repeat existing sentences. "
                    "Begin exactly where the previous assistant message stopped, completing the unfinished sentence if needed. "
                    "Write only the continuation text."
                )
            }
        ]

    if native_reasoning and think is not False:
        system_prompt = (system_prompt + '\n\n' if system_prompt else '') + LIVE_INPUT_GUIDE
    if system_prompt:
        ollama_messages = [
            {
                "role": "system",
                "content": system_prompt
            }
        ] + ollama_messages

    options = {
        "num_predict": num_predict,
        "num_ctx": num_ctx
    }
    raw_sampling = data.get("sampling")
    if not isinstance(raw_sampling, dict) and isinstance(data.get("settings"), dict):
        raw_sampling = data["settings"].get("sampling")
    if isinstance(raw_sampling, dict):
        sampling_specs = (
            ("temperature", float, 0.0, 2.0),
            ("top_p", float, 0.0, 1.0),
            ("top_k", int, 0, 1000),
            ("min_p", float, 0.0, 1.0),
            ("repeat_penalty", float, 0.0, 3.0),
            ("presence_penalty", float, -2.0, 2.0),
            ("frequency_penalty", float, -2.0, 2.0),
            ("dry_multiplier", float, 0.0, 5.0),
            ("dry_base", float, 1.0, 5.0),
            ("dry_allowed_length", int, 0, 64),
            ("seed", int, -2147483648, 2147483647),
        )
        for key, caster, lo, hi in sampling_specs:
            raw_val = raw_sampling.get(key)
            if raw_val is None or raw_val == "" or isinstance(raw_val, bool):
                continue
            try:
                num_val = float(raw_val)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(num_val):
                continue
            val = caster(num_val)
            if lo <= val <= hi:
                options[key] = val

    payload = {
        "model": model,
        "messages": ollama_messages,
        "think": think,
        "stream": False,
        "options": options
    }

    if think is None:
        payload.pop("think", None)
    if native_reasoning:
        payload['illama_capture_reasoning'] = True
        payload['illama_live_id'] = job.id
        payload['illama_tps_limit'] = job.tps_limit
        if not hidden_continue or continuing_thought:
            payload['illama_reasoning_slot'] = hashlib.sha256(chat['id'].encode('utf-8')).hexdigest()[:24]
    if resume_reasoning:
        path, signature = reasoning_checkpoint_location(chat['id'], model, messages)
        try:
            saved = _read_json(path)
        except (OSError, ValueError):
            saved = {}
        checkpoint = saved.get('checkpoint') if isinstance(saved, dict) and saved.get('signature') == signature else None
        payload['illama_continue_reasoning'] = checkpoint if isinstance(checkpoint, dict) else {}
        if not payload['illama_continue_reasoning'] and target.get('math_tool_results'):
            payload['messages'].insert(-1, {'role': 'user', 'content': '이전 수학 도구 실행 결과\n' +
                                        json.dumps(target['math_tool_results'], ensure_ascii=False)})
    if model.startswith("api/") and selection is not None:
        payload["thinking_selection"] = selection

    inference_started = time.perf_counter()
    job.publish({"type": "start", "chat_id": chat["id"], "search_results": search_results})
    content_parts, thinking_parts, result = [], [], {}
    with closing(stream_with_math_tools(payload, chat["id"], math_tools_enabled, timeout=600,
            output_budget=output_ctx if hidden_continue else None,
            progress=lambda state: job.publish({"type": "progress", **state}))) as chunks:
        for chunk in chunks:
            job.check_cancelled()
            delta = chunk.get("message") or {}
            content = delta.get("content") or ""
            reasoning = delta.get("thinking") or ""
            content_parts.append(content)
            thinking_parts.append(reasoning)
            result.update({key: value for key, value in chunk.items() if key != "message"})
            job.publish({"type": "delta" if content or reasoning else "artifacts" if "math_artifacts" in chunk else "ping",
                         "content": content, "thinking": reasoning,
                         **({"forced_thought":chunk["forced_thought"]} if "forced_thought" in chunk else {}),
                         "generation_metrics": generation_metrics(result),
                         **({"math_artifacts": clean_math_artifacts(chunk["math_artifacts"]),
                             "math_tool_results": clean_math_results(chunk.get("math_tool_results"))}
                            if "math_artifacts" in chunk else {})})
    result["message"] = {"content": "".join(content_parts), "thinking": "".join(thinking_parts)}
    inference_seconds = max(0.0, time.perf_counter() - inference_started)

    message = result.get("message", {})
    reply = message.get("content", "") or ""
    thinking = message.get("thinking", "") or ""

    if not thinking:
        fallback_thinking, fallback_reply = split_think_tags(reply)
        if fallback_thinking:
            thinking = fallback_thinking
            reply = fallback_reply

    job.seal_inputs()
    assistant_msg = {
        "role": "assistant",
        "live_inputs": job.applied_inputs(),
        "math_artifacts": clean_math_artifacts(result.get("math_artifacts")),
        "math_tool_results": clean_math_results(result.get("math_tool_results")),
        "content": reply,
        "thinking": thinking,
        "search_results": search_results,
        "generation_metrics": generation_metrics(result, completed=True)
    }

    job.check_cancelled()
    messages = merge_generation_messages(job.messages, assistant_msg, data.get("append_to_index"))
    if result.get('reasoning_checkpoint') and thought_only(messages[-1]):
        path, signature = reasoning_checkpoint_location(chat['id'], model, messages)
        try:
            _atomic_write_json(path, {'signature': signature, 'checkpoint': result['reasoning_checkpoint']}, compact=True)
        except OSError as exc:
            # The saved thought text still supports continuation if its token checkpoint cannot be written.
            logging.warning('Could not save reasoning tokens for chat %s: %s', chat['id'], exc)

    chat["messages"] = messages
    chat["model"] = model
    if isinstance(data.get("settings"), dict):
        chat["settings"] = data.get("settings")
    if not chat.get("custom_title", False):
        chat["title"] = make_title(messages)

    try:
        prompt_tokens = int(result.get("prompt_eval_count", 0) or 0)
    except Exception:
        prompt_tokens = 0
    try:
        generated_tokens = int(result.get("eval_count", 0) or 0)
    except Exception:
        generated_tokens = 0

    context_tokens = prompt_tokens + generated_tokens + int(result.get('injected_tokens') or 0)
    chat["runtime_stats"] = {
        "last_inference_seconds": round(inference_seconds, 3),
        "context_tokens": context_tokens if context_tokens > 0 else None,
        "prompt_tokens": prompt_tokens, "output_tokens": generated_tokens,
        "cached_input_tokens": result.get("prompt_eval_cached_count")
    }
    chat["updated_at"] = now_iso()

    response = {
        "reply": reply,
        "thinking": thinking,
        "search_results": search_results,
        "messages": messages,
        "runtime_stats": chat.get("runtime_stats", {}),
        "chat": chat
    }
    return response


def persist_chat_generation(snapshot, request):
    with STORE_LOCK:
        current = get_chat(snapshot['chat_id'])
        if not current:
            return
        view = snapshot['chat']
        for key in ('messages', 'model', 'runtime_stats'):
            if key in view:
                current[key] = view[key]
        if current.get('generation', {}).get('id') != snapshot['id'] and isinstance(request.get('settings'), dict):
            current['settings'] = request['settings']
        current['generation'] = {k: v for k, v in snapshot.items() if k != 'chat'}
        current['updated_at'] = now_iso()
        if not current.get('custom_title', False):
            current['title'] = make_title(current['messages'])
        save_chat(current)


CHAT_GENERATIONS = GenerationStore(get_chat, persist_chat_generation, execute_chat_generation)


def chat_generation_snapshot(chat_id):
    # Order recovery with admission and persistence of new generations.
    with CHAT_GENERATIONS.lock:
        job = CHAT_GENERATIONS.current(chat_id)
        if job:
            return job.view()
        with STORE_LOCK:
            chat = get_chat(chat_id)
            if not chat:
                raise ValueError('chat not found')
            generation = dict(chat.get('generation') or {})
            if generation.get('active'):
                # A server restart cannot retain a worker. Never silently re-submit it.
                generation.update(state='interrupted', active=False,
                                  error='서버가 재시작되어 생성이 중단됐습니다. 저장된 부분 응답을 확인하십시오.')
                chat['generation'] = generation
                save_chat(chat)
            return {**generation, 'state': generation.get('state', 'idle'), 'active': False,
                    'chat_id': chat_id, 'chat': chat}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def api_settings_request(self):
        if self.command == "GET" and self.path in ("/api-settings.js", "/api-settings.css", "/inference-network.js", "/inference-network.css", "/bounded-select.js", "/bounded-select.css"):
            body = (SHARED_WEB_DIR / self.path.lstrip("/")).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ("text/javascript" if self.path.endswith(".js") else "text/css") + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return True
        if self.path != "/api/providers" and not self.path.startswith("/api/providers/"):
            return False
        expected = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}",
                    f"{self.connection.getsockname()[0]}:{self.server.server_port}"}
        if self.headers.get("Host") not in expected or (self.headers.get("Origin") and self.headers["Origin"] not in {"http://" + h for h in expected}):
            json_response(self, {"error": "다른 사이트에서 보낸 API 설정 요청은 허용하지 않습니다."}, 403)
            return True
        try:
            data = {}
            if self.command == "POST":
                if self.headers.get("X-API-Settings") != "1":
                    json_response(self, {"error": "앱에서 보낸 설정 요청이 아닙니다."}, 403)
                    return True
                size = int(self.headers.get("Content-Length", 0))
                if size < 0 or size > 200000:
                    raise ProviderError("요청 크기가 올바르지 않습니다.")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ProviderError("JSON 객체가 필요합니다.")
            json_response(self, API_PROVIDERS.dispatch(self.command, self.path, data))
        except (ValueError, OSError) as exc:
            json_response(self, {"error": str(exc)}, 400)
        return True

    def local_runtime_request(self):
        if self.path == "/api/health" and self.command == "GET":
            json_response(self, {"app": "llm-mobile", "local_runtime": True,
                                 "active_inference": LOCAL_INFERENCE.active if LOCAL_INFERENCE else 0, "chat_generations": CHAT_GENERATIONS.counts()})
            return True
        if self.path != "/api/inference-nodes" and not self.path.startswith("/api/inference-nodes/"):
            return False
        expected = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}",
                    f"{self.connection.getsockname()[0]}:{self.server.server_port}"}
        if self.headers.get("Host") not in expected or (self.headers.get("Origin") and self.headers["Origin"] not in {"http://"+h for h in expected}):
            json_response(self, {"error": "다른 사이트의 로컬 실행 요청은 허용하지 않습니다."}, 403)
            return True
        try:
            data = {}
            if self.command == "POST":
                if self.headers.get("X-Character-Chat") != "1":
                    json_response(self, {"error": "앱에서 보낸 실행 요청이 아닙니다."}, 403)
                    return True
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 20000:
                    raise ValueError("실행 요청 크기가 올바르지 않습니다.")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("JSON 객체가 필요합니다.")
            json_response(self, local_inference().dispatch(self.command, self.path, data))
        except (ValueError, OSError, RuntimeError) as exc:
            json_response(self, {"error": str(exc)}, getattr(exc, "status", 400))
        return True

    def record_storage_request(self):
        if self.path != "/api/record-storage":
            return False
        hosts = {f"localhost:{self.server.server_port}", f"127.0.0.1:{self.server.server_port}"}
        origin = self.headers.get("Origin")
        if (self.client_address[0] not in ("127.0.0.1", "::1") or self.headers.get("Host") not in hosts
                or (origin and origin not in {"http://" + host for host in hosts})
                or self.headers.get("X-Record-Storage") != "1"):
            json_response(self, {"error": "서버 PC의 localhost에서 저장 위치를 설정하십시오."}, 403)
            return True
        try:
            with STORE_LOCK:
                if self.command == "POST":
                    if not 0 < int(self.headers.get("Content-Length", 0)) <= 16000:
                        raise ValueError("요청 길이가 올바르지 않습니다.")
                    value = get_request_json(self).get("folder")
                    if not isinstance(value, str):
                        raise ValueError("폴더 경로가 필요합니다.")
                    folder = Path(value)
                    if value and (not folder.is_absolute() or not folder.is_dir()):
                        raise ValueError("연결된 기존 폴더의 전체 경로를 입력하십시오.")
                    destination = folder.resolve() if value else DATA_DIR
                    _atomic_write_json(DATA_DIR / "record-storage.json", {"folder": str(destination) if destination != DATA_DIR else ""})
                result = chat_storage_settings()
            json_response(self, result)
        except (ValueError, OSError) as exc:
            json_response(self, {"error": str(exc)}, 400)
        return True

    def do_GET(self):
        if self.path == "/api/record-storage" and self.record_storage_request():
            return
        parsed=urllib.parse.urlsplit(self.path)
        if parsed.path.startswith('/math-web/'):
            relative=urllib.parse.unquote(parsed.path[len('/math-web/'):]);target=(MATH_WEB_DIR/relative).resolve()
            if not target.is_relative_to(MATH_WEB_DIR.resolve()) or not target.is_file() or target.suffix not in ('.js','.css','.woff2'):
                self.send_error(404);return
            raw=target.read_bytes();mime={'.js':'application/javascript','.css':'text/css','.woff2':'font/woff2'}[target.suffix]
            self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(raw)));self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(raw);return
        if parsed.path == "/attachment/document":
            query = urllib.parse.parse_qs(parsed.query)
            chat_id = query.get("chat_id", [""])[0]
            attachment_id = query.get("id", [""])[0]
            current = get_chat(chat_id) if chat_id and attachment_id else None
            if current:
                for message in current.get("messages", []):
                    for attachment in message.get("attachments", []):
                        if not isinstance(attachment, dict) or attachment.get("id") != attachment_id:
                            continue
                        if _classify_attachment(attachment.get("name"), attachment.get("mime")) != "document":
                            continue
                        path = _attachment_path(chat_id, attachment)
                        if not path or not path.is_file():
                            break
                        try:
                            parts = _document_parts(path, attachment["name"])
                        except ValueError as error:
                            json_response(self, {"error": str(error)}, status=422)
                        else:
                            json_response(self, {"parts": parts})
                        return
            json_response(self, {"error": "첨부 문서를 찾을 수 없습니다."}, status=404)
            return
        if parsed.path=='/math/artifact':
            qs=urllib.parse.parse_qs(parsed.query);identity=qs.get('id',[''])[0];chat_id=qs.get('chat_id',[''])[0]
            try:
                if not re.fullmatch(r'[0-9a-f]{64}',identity):raise ValueError('Bad artifact id')
                target=_attachment_dir(chat_id)/'math'/(identity+'.svg')
                raw=target.read_bytes()
            except (ValueError,OSError):self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type','image/svg+xml');self.send_header('Content-Length',str(len(raw)));self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Security-Policy',"sandbox; default-src 'none'; style-src 'unsafe-inline'");self.end_headers();self.wfile.write(raw);return
        if self.local_runtime_request():
            return
        if self.api_settings_request():
            return
        if self.path == "/" or self.path.startswith("/?"):
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/gpu_stats":
            try:
                json_response(self, {"gpus": get_gpu_stats()})
            except FileNotFoundError:
                json_response(self, {
                    "gpus": [],
                    "error": "nvidia-smi not found"
                }, status=503)
            except subprocess.TimeoutExpired:
                json_response(self, {
                    "gpus": [],
                    "error": "nvidia-smi timed out"
                }, status=503)
            except subprocess.CalledProcessError as e:
                detail = (e.stderr or e.stdout or str(e)).strip()
                json_response(self, {
                    "gpus": [],
                    "error": detail or "nvidia-smi failed"
                }, status=503)
            except Exception as e:
                json_response(self, {"gpus": [], "error": str(e)}, status=500)
            return

        if self.path.startswith("/model_thinking?"):
            params = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            model = params.get("model", [""])[0]
            if not model or len(model) > 512:
                json_response(self, {"error": "모델을 선택하십시오."}, status=400)
                return
            resolved = model
            if UNIFIED_CONTROLLER is not None:
                import app_api
                resolved = app_api.resolve_model_id(UNIFIED_CONTROLLER, model)
            info = dict(THINKING_REGISTRY.get(resolved, refresh=params.get("refresh") == ["1"]))
            info["model"] = model
            json_response(self, info)
            return

        if self.path == "/models":
            try:
                data = get_ollama_json("/api/tags", timeout=10)
                models = data.get("models", [])
                simplified = []
                for m in models:
                    name = m.get("name")
                    if name:
                        simplified.append({
                            "name": name,
                            "size": m.get("size"),
                            "modified_at": m.get("modified_at"),
                            "display_name": m.get("display_name"),
                            "is_preset": m.get("is_preset", False)
                        })

                simplified.sort(key=lambda x: x["name"].lower())
                json_response(self, {"models": simplified})
            except Exception as e:
                json_response(self, {"error": str(e)}, status=500)
            return

        if self.path == "/chats":
            try:
                chats = []
                for c in list_chats():
                    chats.append({
                        "id": c.get("id"),
                        "title": c.get("title") or "새 채팅",
                        "created_at": c.get("created_at"),
                        "updated_at": c.get("updated_at"),
                        "updated_at_local": short_local_time(c.get("updated_at", "")),
                        "model": c.get("model", ""),
                        "custom_title": bool(c.get("custom_title", False)),
                        "runtime_stats": c.get("runtime_stats") if isinstance(c.get("runtime_stats"), dict) else {}
                    })
                json_response(self, {"chats": chats})
            except Exception as e:
                json_response(self, {"error": str(e)}, status=500)
            return

        if self.path.startswith("/chat_generation?"):
            from urllib.parse import parse_qs, urlparse
            try:
                chat_id = parse_qs(urlparse(self.path).query).get('chat_id', [''])[0]
                json_response(self, {'generation': chat_generation_snapshot(chat_id)})
            except ValueError as exc:
                json_response(self, {'error': str(exc)}, 404)
            return

        if self.path.startswith("/chat_session"):
            try:
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                chat_id = qs.get("id", [""])[0]
                chat = get_chat(chat_id)
                if not chat:
                    json_response(self, {"error": "chat not found"}, status=404)
                    return
                generation = chat_generation_snapshot(chat_id)
                if generation.get('active'):
                    chat = generation['chat']
                json_response(self, {"chat": chat, "generation": {k: v for k, v in generation.items() if k != 'chat'}})
            except Exception as e:
                json_response(self, {"error": str(e)}, status=500)
            return

        self.send_error(404)

    def do_POST(self):
        if self.path == "/api/record-storage" and self.record_storage_request():
            return
        if self.local_runtime_request():
            return
        if self.api_settings_request():
            return
        if self.path == "/chats":
            try:
                data = get_request_json(self)
                chat = create_chat(
                    model=str(data.get("model", "") or ""),
                    settings=data.get("settings") if isinstance(data.get("settings"), dict) else None
                )
                json_response(self, {"chat": chat})
            except Exception as e:
                json_response(self, {"error": str(e)}, status=500)
            return

        if self.path == "/rename_chat":
            try:
                data = get_request_json(self)
                chat_id = str(data.get("id", "") or "")
                title = str(data.get("title", "") or "").strip()
                if not chat_id:
                    json_response(self, {"error": "id is required"}, status=400)
                    return
                if not title:
                    json_response(self, {"error": "title is required"}, status=400)
                    return
                if len(title) > 160:
                    title = title[:160].rstrip()
                with STORE_LOCK:
                    chat = get_chat(chat_id)
                    if not chat:
                        json_response(self, {"error": "chat not found"}, status=404)
                        return
                    chat["title"] = title
                    chat["custom_title"] = True
                    chat["updated_at"] = now_iso()
                    save_chat(chat)
                json_response(self, {"chat": chat})
            except Exception as e:
                json_response(self, {"error": str(e)}, status=500)
            return

        if self.path == "/upload_attachment":
            try:
                data = get_request_json(self)
                chat_id = str(data.get("chat_id", "") or "")
                if not chat_id or not get_chat(chat_id):
                    json_response(self, {"error": "chat not found"}, status=404)
                    return

                name = str(data.get("name", "attachment") or "attachment")
                mime = str(data.get("mime", "application/octet-stream") or "application/octet-stream")
                encoded = str(data.get("data_base64", "") or "")
                if not encoded:
                    json_response(self, {"error": "attachment data is required"}, status=400)
                    return
                try:
                    raw = base64.b64decode(encoded, validate=True)
                except Exception:
                    json_response(self, {"error": "invalid base64 attachment"}, status=400)
                    return
                if len(raw) > MAX_ATTACHMENT_BYTES:
                    json_response(self, {"error": "attachment exceeds 25MB"}, status=413)
                    return

                attachment = save_attachment(chat_id, name, mime, raw)
                json_response(self, {"attachment": attachment})
            except Exception as e:
                json_response(self, {"error": str(e)}, status=500)
            return

        if self.path == "/save_chat":
            try:
                data = get_request_json(self)
                chat_id = data.get("id")
                # Admission, terminal saves and browser edits share this lock
                # order. Socket writes below must never hold either lock.
                with CHAT_GENERATIONS.lock:
                    running = CHAT_GENERATIONS.current(chat_id)
                    settings_only = bool(running and running.active) or data.get('settings_only') is True
                    with STORE_LOCK:
                        chat = get_chat(chat_id) if chat_id else None
                        if chat:
                            if settings_only:
                                # A browser's stale/partial history cannot replace server output.
                                if isinstance(data.get('settings'), dict):
                                    chat['settings'] = data['settings']
                                    save_chat(chat)
                            else:
                                messages = sanitize_messages(data.get("messages", []))
                                chat["messages"] = messages
                                chat["model"] = str(data.get("model", "") or chat.get("model", ""))
                                if isinstance(data.get("settings"), dict):
                                    chat["settings"] = data.get("settings")
                                if not chat.get("custom_title", False):
                                    chat["title"] = make_title(messages)
                                chat["updated_at"] = now_iso()
                                save_chat(chat)
                    if chat and settings_only and running:
                        chat = running.view()['chat']
                if not chat:
                    json_response(self, {"error": "chat not found"}, status=404)
                    return
                json_response(self, {"chat": chat})
            except Exception as e:
                json_response(self, {"error": str(e)}, status=500)
            return

        if self.path in ("/chat_input", "/chat_tps", "/chat_pause"):
            try:
                data = get_request_json(self)
                job = CHAT_GENERATIONS.current(data.get('chat_id'))
                if not job or job.id != data.get('generation_id'):
                    raise GenerationConflict('이 생성은 종료되었습니다.')
                if self.path in ("/chat_tps", "/chat_pause"):
                    from unified_inference import controller, deepseek
                    import live_input
                    if self.path == "/chat_tps":
                        control = {'limit':live_input.rate(data.get('limit'))}
                    else:
                        if type(data.get('paused')) is not bool: raise GenerationConflict('paused must be boolean')
                        control = {'paused':data['paused']}
                    model = job.chat.get('model', '')
                    if not job.active or not model.startswith('illama/'):
                        raise GenerationConflict('조절할 수 있는 로컬 생성이 없습니다.')
                    with job.control_lock:
                        try:
                            live_input.submit(controller(), deepseek(model), job.id, None, **control)
                        except Exception as exc:
                            raise GenerationConflict(str(exc)) from exc
                        with job.condition:
                            if 'paused' in control: job.decode_paused = control['paused']
                            else: job.tps_limit = control['limit']
                        job.publish({'type':'decode_control', **control})
                    json_response(self, control)
                    return
                def deliver(model, ident, text, force_id=None):
                    from unified_inference import controller, deepseek
                    import live_input
                    try:
                        live_input.submit(controller(), deepseek(model), ident, text, force_id)
                    except Exception as exc:
                        raise GenerationConflict(str(exc)) from exc
                state = job.send_input(data.get('id'), data.get('text'), deliver)
                json_response(self, {'state':state})
            except (ValueError, RuntimeError, OSError) as exc:
                json_response(self, {'error':str(exc)}, 409)
            return

        if self.path == "/chat_cancel":
            try:
                data = get_request_json(self)
                job = CHAT_GENERATIONS.cancel(str(data.get('chat_id') or ''), str(data.get('generation_id') or ''), str(data.get('request_id') or ''))
                json_response(self, {'generation': job.view() if job else {'state': 'cancel_requested', 'active': False}})
            except ValueError as exc:
                json_response(self, {'error': str(exc)}, 404)
            return

        if self.path == "/chat":
            try:
                data = get_request_json(self)
                chat = get_chat(data.get('chat_id')) if data.get('chat_id') else None
                if not chat:
                    chat = create_chat(model=str(data.get('model') or ''), settings=data.get('settings'))
                data['chat_id'] = chat['id']
                data['messages'] = sanitize_messages(data.get('messages', []))
                if not data.get('model') or not data['messages']:
                    json_response(self, {'error': 'model and non-empty messages are required'}, 400)
                    return
                job = CHAT_GENERATIONS.start(data)
                if data.get('background') is True:
                    json_response(self, {'generation': job.view()}, 202)
                elif data.get('stream') is True:
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/x-ndjson; charset=utf-8')
                    self.send_header('Cache-Control', 'no-cache, no-transform')
                    self.send_header('X-Accel-Buffering', 'no')
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    self.close_connection = True
                    for event in job.stream():
                        stream_event(self, event)
                else:
                    for _ in job.stream():
                        pass
                    if job.response is not None:
                        json_response(self, job.response)
                    else:
                        json_response(self, {'error': job.error, 'generation': job.view()}, 500)
            except GenerationConflict as exc:
                json_response(self, {'error': str(exc)}, 409)
            except (BrokenPipeError, ConnectionResetError):
                pass  # This viewer disconnected; the server worker still owns inference.
            except Exception as exc:
                try:
                    json_response(self, {'error': str(exc)}, 500)
                except OSError:
                    pass
            return

        self.send_error(404)

    def do_DELETE(self):
        if self.path.startswith("/chat_session"):
            try:
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                chat_id = qs.get("id", [""])[0]
                if not chat_id:
                    json_response(self, {"error": "id is required"}, status=400)
                    return
                running = CHAT_GENERATIONS.current(chat_id)
                if running and running.active:
                    json_response(self, {'error': '이 채팅의 생성을 중지한 뒤 삭제하십시오.'}, 409)
                    return
                deleted = delete_chat(chat_id)
                json_response(self, {"deleted": deleted})
            except Exception as e:
                json_response(self, {"error": str(e)}, status=500)
            return

        self.send_error(404)


if __name__ == "__main__":
    import runpy, sys
    app_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(app_root))
    runpy.run_path(str(app_root / "illama.py"), run_name="__main__")
