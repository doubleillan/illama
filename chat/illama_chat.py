from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from datetime import datetime, timezone
import json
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
import math_tools

# API 연결·로컬 추론·생각 설정·속도 표시 모듈(api_providers.py 등)과 그 화면(web/api-settings.js 등)은 이 폴더에 있다.
SHARED_WEB_DIR = Path(__file__).resolve().parent / "web"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_providers import ProviderError, is_api_model
from illama_inference import LocalProviderManager as ProviderManager
from local_inference import LocalInferenceError
from unified_inference import UnifiedLocalInference as LocalInference
from thinking_controls import selected_value, reasoning_effort
from unified_inference import UnifiedThinkingRegistry as ThinkingRegistry
from runtime_metrics import openai_metrics, generation_metrics, sanitize_generation_metrics

# Ollama는 PC에서 별도로 실행되어 있어야 한다.
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
STRATA_BASE_URL = "http://127.0.0.1:8080"
STRATA_MODEL_PREFIX = "strata/"

# 폰에서 접속할 Python 미니 웹 UI 포트
HOST = "0.0.0.0"
PORT = 8000

# 채팅 내역은 이 스크립트 옆의 폴더에 저장된다.
SCRIPT_DIR = Path(__file__).resolve().parent
MATH_WEB_DIR = SCRIPT_DIR / "math_web"
DATA_DIR = Path(os.environ.get("ILLAMA_CHAT_DATA") or SCRIPT_DIR.parents[1] / "LLM" / "ollama_mobile_data").resolve()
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
MAX_ATTACHMENTS_PER_MESSAGE = 8
STORE_LOCK = threading.RLock()
STORE_VERSION = 2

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
      padding-top: 7px;
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 11px;
      line-height: 1.5;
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

    .bottom-settings[open] .settings-grid{max-height:min(440px,52dvh);overflow:auto;overscroll-behavior:contain}
    .settings-row{grid-template-columns:minmax(0,1fr) auto auto;min-width:0}
    .model-settings-navigation{display:none}
    [data-api-model-picker]{padding:14px 0;border-bottom:1px solid var(--border);margin-bottom:16px}
    [data-api-model-picker] label{display:grid;gap:8px;margin-bottom:10px}
    [data-api-model-picker] .runtime-actions{display:flex;gap:8px;flex-wrap:wrap}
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
          <summary>모델 / 기능</summary>
        <div class="settings-grid">
          <div class="settings-row">
            <select id="modelSelect" aria-label="로컬 모델"></select>
            <button onclick="loadModels()">새로고침</button>
          </div>

          <label class="theme-row">
            <span>테마</span>
            <select id="themeSelect" aria-label="theme">
              <option value="dark">다크</option>
              <option value="light">라이트</option>
            </select>
          </label>

          <label class="system-row">
            <span>System</span>
            <textarea id="systemPromptInput">You are an abliterated model.</textarea>
          </label>

          <div class="number-row">
            <span>입력 컨텍스트</span>
            <input id="inputCtxInput" type="number" min="1152" max="1048576" step="1024" value="262144">
          </div>

          <div class="number-row">
            <span>출력 컨텍스트</span>
            <input id="numPredictInput" type="number" min="128" max="32768" step="128" value="4096">
          </div>


          <p id="thinkingNote" style="font-size:12px;color:var(--muted);margin:4px 0" role="status"></p>
          <div class="options">
            <label class="option">
              <span style="white-space:nowrap">사고 강도</span>
              <select id="thinkingSelect" aria-label="사고 강도"><option value="default">모델 기본값</option></select>
            </label>

            <label class="option">
              <input id="keepScrollToggle" type="checkbox" checked>
              자동 스크롤
            </label>

            <label class="option">
              <input id="webSearchToggle" type="checkbox">
              인터넷 검색
            </label>
          <span class="hint">수학·그래프 도구는 필요할 때 자동 호출합니다.</span>
          </div>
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
const MAX_ATTACHMENTS_PER_MESSAGE = 8;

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
let thinkingRevision = 0, thinkingModel = '', thinkingReady = Promise.resolve();
function loadThinking(model, preferred = 'default', refresh = false) {
  const revision = ++thinkingRevision;
  thinkingModel = model;
  thinkingSelect.disabled = true;
  thinkingSelect.replaceChildren(new Option('모델 기본값', 'default'));
  thinkingNote.textContent = '사고 단계 확인 중…';
  thinkingReady = (async () => {
    try {
      const res = await fetch('/model_thinking?model=' + encodeURIComponent(model) + (refresh ? '&refresh=1' : ''), {cache:'no-store'});
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || '지원 정보 조회 실패');
      if (revision !== thinkingRevision) return;
      thinkingSelect.replaceChildren(...data.choices.map(c => new Option(c.label, c.id)));
      thinkingSelect.value = data.choices.some(c => c.id === preferred) ? preferred : 'default';
      thinkingNote.textContent = data.note || '';
      thinkingSelect.disabled = data.choices.length < 2;
    } catch (error) {
      if (revision !== thinkingRevision) return;
      thinkingNote.textContent = '지원 정보를 확인하지 못했습니다. 모델 기본값을 사용합니다.';
    }
    window.BoundedSelect?.sync(thinkingSelect);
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

function getOutputCtx() {
  const n = parseInt(numPredictInput.value || "4096", 10);
  if (!Number.isFinite(n)) return 4096;
  return Math.max(128, Math.min(n, 32768));
}

// The largest context any local engine here serves (DeepSeek V4.1); 262,144 stays the default for a new chat.
const MAX_CONTEXT = 1048576;
function getMaxCtx() {
  const n = parseInt(inputCtxInput.value || "262144", 10);
  return Math.max(getOutputCtx() + 1024, Math.min(Number.isFinite(n) ? n : 262144, MAX_CONTEXT));
}
function getInputCtx() { return getMaxCtx() - getOutputCtx(); }
function normalizeContextInputs() {
  inputCtxInput.value = String(getMaxCtx());
  numPredictInput.value = String(getOutputCtx());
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
    thinking_selection: thinkingSelect.value,
    thinking_model: thinkingModel,
    keep_scroll: keepScrollToggle.checked,
    web_search: webSearchToggle.checked,
    math_tools: true,
    input_ctx: inputCtx,
    context_limit: getMaxCtx(),
    output_ctx: outputCtx,
    num_predict: outputCtx,
    num_ctx: Math.min(inputCtx + outputCtx, MAX_CONTEXT),
    system_prompt: systemPromptInput.value || "",
    settings_open: settingsDetails.open
  };
}

function applySettings(settings) {
  if (!settings) return;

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
  if (typeof settings.system_prompt === "string") {
    systemPromptInput.value = settings.system_prompt;
  } else {
    systemPromptInput.value = DEFAULT_SYSTEM_PROMPT;
  }
  if (typeof settings.settings_open === "boolean") {
    settingsDetails.open = settings.settings_open;
  }
}

function normalizeMessage(m) {
  return {
    role: m.role,
    content: m.content || "",
    thinking: typeof m.thinking === "string" ? m.thinking : "",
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
    return;
  }

  currentTitle.textContent = chat.title || "새 채팅";
  const model = modelSelect.value || chat.model || "";
  currentSubTitle.textContent = model ? model : "모델 미선택";
}

function generationMetricsText(message) {
  const metrics = message.generation_metrics || {};
  const valid = value => typeof value === 'number' && Number.isFinite(value) && value >= 0;
  // older saved messages carry only the prefill time in seconds
  const prefill = valid(metrics.prefill_tps) ? metrics.prefill_tps.toFixed(1) + ' tok/s'
    : valid(metrics.prefill_seconds) ? metrics.prefill_seconds.toFixed(2) + '초' : '미측정';
  const speed = valid(metrics.generation_tps) ? metrics.generation_tps.toFixed(1) + ' tok/s' : '미측정';
  const load = valid(metrics.load_seconds) && metrics.load_seconds >= 0.05 ? '모델 적재 ' + metrics.load_seconds.toFixed(1) + '초 · ' : '';
  return (message.math_tool_results?.length ? '최종 답변 · ' : '') + (metrics.scope === 'continuation' ? '최근 이어쓰기 · ' : '') + load + '프리필 ' + prefill + ' · 생성 ' + speed;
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

    if (m.role === "assistant" && m.thinking) {
      const thinkingBox = document.createElement("div");
      thinkingBox.className = "thinking-box";

      const details = document.createElement("details");
      details.className = "thinking-details";
      details.open = true;

      const summary = document.createElement("summary");
      summary.textContent = "THINKING";

      const thinkingBody = document.createElement("div");
      thinkingBody.textContent = m.thinking;

      details.appendChild(summary);
      details.appendChild(thinkingBody);
      thinkingBox.appendChild(details);
      div.appendChild(thinkingBox);
    }

    if (Array.isArray(m.attachments) && m.attachments.length > 0) {
      const attachmentWrap = document.createElement("div");
      attachmentWrap.className = "message-attachments";
      m.attachments.forEach(att => {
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
      metrics.textContent = generationMetricsText(m);
      metrics.title = "엔진이 보고한 입력 처리 시간과 생성 토큰 속도입니다. 로드·대기 시간은 제외합니다. 값이 없는 응답은 미측정으로 표시합니다.";
      div.appendChild(metrics);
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
    meta.textContent = (chat.updated_at_local || "") + (chat.model ? " · " + chat.model : "");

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
  if (editIndex === null) return;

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

function displayModel(name) {
  if(name.startsWith('illama/'))return name.slice(7)+' · illama';
  if(name.startsWith('kllama/'))return name.slice(7)+' · kllama.cpp';
  if(name.startsWith('strata/'))return name.slice(7)+' · Strata';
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
    local.sort((a,b)=>Number(b.name.startsWith('kllama/'))-Number(a.name.startsWith('kllama/'))||a.name.localeCompare(b.name));
    modelSelect.replaceChildren(...local.map(model=>new Option(displayModel(model.name),model.name)));
    if(before)restoreModelSelection(before);
    if(!modelSelect.options.length)modelSelect.add(new Option('로컬 모델 없음',''));
    window.BoundedSelect?.sync(modelSelect);
    updateHeader(getCurrentMeta());
    await loadThinking(modelSelect.value, thinkingModel === modelSelect.value ? thinkingSelect.value : 'default', true);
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
  if (isSending) abortRequest();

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
  if (isSending) abortRequest();
  try {
    const res = await fetch("/chat_session?id=" + encodeURIComponent(id));
    const data = await res.json();

    if (!res.ok) throw new Error(data.error || "open chat failed");

    currentChatId = data.chat.id;
    clearPendingAttachments();
    messages = (data.chat.messages || []).map(normalizeMessage);
    currentRuntimeStats = data.chat.runtime_stats || {last_inference_seconds: null, context_tokens: null};
    renderGpuStatus();

    if (data.chat.model) {
      restoreModelSelection(data.chat.model);
    }

    applySettings(data.chat.settings);
    await thinkingReady;
    safeLocalStorageSet(LAST_CHAT_KEY, currentChatId);

    updateHeader(data.chat);
    render();
    if (rerenderList) await refreshChatsKeepCurrent();
    setStatus("ready");
  } catch (e) {
    setStatus("open error");
    addError("채팅 열기 실패:\n" + e);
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
        settings: currentSettings()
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
  return window.matchMedia("(max-width: 520px)").matches ? 52 : 54;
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

function clearPendingAttachments() {
  pendingAttachments = [];
  attachmentInput.value = "";
  renderPendingAttachments();
}

attachmentInput.addEventListener("change", () => {
  const selected = Array.from(attachmentInput.files || []);
  attachmentInput.value = "";

  for (const file of selected) {
    if (pendingAttachments.length >= MAX_ATTACHMENTS_PER_MESSAGE) {
      addError(`한 메시지에는 파일을 최대 ${MAX_ATTACHMENTS_PER_MESSAGE}개까지 첨부할 수 있다.`);
      break;
    }
    if (file.size > MAX_ATTACHMENT_BYTES) {
      addError(`${file.name}: 파일 크기는 25MB 이하여야 한다.`);
      continue;
    }
    pendingAttachments.push(file);
  }
  renderPendingAttachments();
});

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

inputEl.addEventListener("input", autoGrowTextarea);
window.addEventListener("resize", autoGrowTextarea);
modelSelect.addEventListener("change", async () => {
  await loadThinking(modelSelect.value);
  updateHeader(getCurrentMeta());
  await saveCurrentChat();
  await refreshChatsKeepCurrent();
});
thinkingSelect.addEventListener("change", saveCurrentChat);
keepScrollToggle.addEventListener("change", saveCurrentChat);
webSearchToggle.addEventListener("change", saveCurrentChat);
themeSelect.addEventListener("change", () => applyTheme(themeSelect.value));
inputCtxInput.addEventListener("change", async () => {
  normalizeContextInputs();
  await saveCurrentChat();
});
numPredictInput.addEventListener("change", async () => {
  normalizeContextInputs();
  await saveCurrentChat();
});
systemPromptInput.addEventListener("change", saveCurrentChat);
systemPromptInput.addEventListener("blur", saveCurrentChat);
settingsDetails.addEventListener("toggle", saveCurrentChat);

editOverlay.addEventListener("click", function(e) {
  if (e.target === editOverlay) closeEditModal();
});

inputEl.addEventListener("keydown", function(e) {
  if (e.key === "Enter" && !e.shiftKey && !isMobile()) {
    e.preventDefault();
    sendMessage();
  }
});

function isMobile() {
  return /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
}

function compactMessagesForOllama() {
  return messages.map(m => ({
    role: m.role,
    content: m.content || "",
    math_artifacts: m.math_artifacts || [], math_tool_results: m.math_tool_results || [],
    attachments: Array.isArray(m.attachments) ? m.attachments : []
  }));
}

function setSending(value) {
  isSending = value;
  sendStopBtn.classList.toggle("running", value);
  sendStopBtn.classList.toggle("primary", !value);
  sendStopBtn.textContent = value ? "■" : "↑";
  sendStopBtn.title = value ? "중지" : "보내기";
  sendStopBtn.setAttribute("aria-label", value ? "생성 중지" : "메시지 보내기");
  attachBtn.disabled = value;
}

function handleSendStop() {
  if (isSending) abortRequest();
  else sendMessage();
}

function abortRequest() {
  if (currentController) {
    currentController.abort();
    setStatus("aborted");
  }
}

async function continueFromAssistant(index) {
  if (isSending) return;

  const target = messages[index];
  if (!target || target.role !== "assistant") return;

  // 화면에 사용자 메시지를 추가하지 않고,
  // 서버 요청에만 hidden_continue 플래그를 보낸 뒤,
  // 생성된 assistant 출력을 기존 assistant 메시지에 이어붙인다.
  messages = messages.slice(0, index + 1);

  render();
  await saveCurrentChat();
  await generateAssistantFromCurrentHistory({
    hidden_continue: true,
    append_to_index: index
  });
}

async function rewindAssistant(index) {
  if (isSending) return;

  const target = messages[index];
  if (!target || target.role !== "assistant") return;

  messages = messages.slice(0, index);
  render();
  await saveCurrentChat();
  await generateAssistantFromCurrentHistory();
}

async function sendMessage() {
  const text = inputEl.value.trim();
  const files = pendingAttachments.slice();

  if ((!text && files.length === 0) || isSending) return;

  if (!currentChatId) {
    try {
      const chat = await createChatOnServer();
      currentChatId = chat.id;
      safeLocalStorageSet(LAST_CHAT_KEY, currentChatId);
    } catch (e) {
      addError("새 채팅 생성 실패:\n" + e);
      return;
    }
  }

  let uploaded = [];
  if (files.length > 0) {
    currentController = new AbortController();
    setSending(true);
    setStatus("upload");
    try {
      for (const file of files) {
        uploaded.push(await uploadAttachment(file, currentController.signal));
      }
    } catch (e) {
      if (e.name !== "AbortError") addError("파일 첨부 실패:\n" + e);
      currentController = null;
      setSending(false);
      return;
    }
    currentController = null;
    setSending(false);
  }

  inputEl.value = "";
  pendingAttachments = [];
  renderPendingAttachments();
  autoGrowTextarea();

  messages.push({
    role: "user",
    content: text,
    thinking: "",
    search_results: [],
    attachments: uploaded
  });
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
  let thinkingBody = row.querySelector(".thinking-details > div");
  if (message.thinking && !thinkingBody) {
    const box = document.createElement("div");
    box.className = "thinking-box";
    const details = document.createElement("details");
    details.className = "thinking-details";
    details.open = true;
    const summary = document.createElement("summary");
    summary.textContent = "THINKING";
    thinkingBody = document.createElement("div");
    details.appendChild(summary);
    details.appendChild(thinkingBody);
    box.appendChild(details);
    row.insertBefore(box, body);
  }
  if (thinkingBody) thinkingBody.textContent = message.thinking || "";
  restoreChatScroll(position);
}

async function generateAssistantFromCurrentHistory(extra = {}) {
  if (isSending) return;
  const model = modelSelect.value;
  if (!model) {
    addError("모델을 선택할 수 없다.");
    return;
  }
  if (!currentChatId) {
    const chat = await createChatOnServer();
    currentChatId = chat.id;
    safeLocalStorageSet(LAST_CHAT_KEY, currentChatId);
  }
  const requestChatId = currentChatId;
  const baseMessages = messages.map(normalizeMessage);
  const requestMessages = compactMessagesForOllama();
  const controller = new AbortController();
  currentController = controller;
  setSending(true);
  setStatus(webSearchToggle.checked ? "search" : "run");
  const appending = typeof extra.append_to_index === "number" &&
    baseMessages[extra.append_to_index]?.role === "assistant";
  const streamIndex = appending ? extra.append_to_index : baseMessages.length;
  let streamed = null;
  let frame = null;
  let receivedOutput = false;
  let completed = false;
  const isCurrent = () => currentChatId === requestChatId && currentController === controller;
  function showDelta(event) {
    if (!isCurrent()) return;
    if (event.type === "progress") {setStatus(event.phase === 'math_tool' ? '수학 도구 실행 중 · '+(event.tool || '') : event.phase === 'tool_model' ? '도구 결과로 답변 작성 중' : InferenceNetwork.phaseLabel(event));return;}
    if (event.type === "start" || event.type === "delta" || event.type === "artifacts") {
      if (!streamed) {
        streamed = normalizeMessage(appending ? baseMessages[streamIndex] : {role: "assistant"});
        if (event.search_results?.length) streamed.search_results = event.search_results;
        messages = baseMessages.map(normalizeMessage);
        if (appending) messages[streamIndex] = streamed;
        else messages.push(streamed);
        render(false);
      }
      if (Array.isArray(event.math_artifacts)) {
        const old=appending?(baseMessages[streamIndex].math_artifacts||[]):[];
        streamed.math_artifacts=[...new Map([...old,...event.math_artifacts].map(x=>[x.id,x])).values()].slice(-8);
        streamed.math_tool_results=event.math_tool_results||[];
      }
      if (event.content) {
        if (appending && streamed.content === baseMessages[streamIndex].content && streamed.content) {
          streamed.content += "\n\n";
        }
        streamed.content += event.content;
        receivedOutput = true;
      }
      if (event.thinking) {
        if (appending && streamed.thinking === baseMessages[streamIndex].thinking && streamed.thinking) {
          streamed.thinking += "\n\n--- CONTINUE ---\n\n";
        }
        streamed.thinking += event.thinking;
        receivedOutput = true;
      }
      if (frame === null) frame = requestAnimationFrame(() => {
        frame = null;
        if (isCurrent()) updateStreamingMessage(streamIndex);
      });
      setStatus("run");
    }
  }
  try {
    await thinkingReady;
    if (model !== modelSelect.value || controller.signal.aborted || !isCurrent()) {
      throw new DOMException('요청 모델이 변경되었습니다.', 'AbortError');
    }
    const requestBody = {
        chat_id: requestChatId,
        model: model,
        messages: requestMessages,
        stream: true,
        thinking_selection: thinkingSelect.value,
        web_search: webSearchToggle.checked,
    math_tools: true,
        input_ctx: getInputCtx(),
        output_ctx: getOutputCtx(),
        num_predict: getNumPredict(),
        num_ctx: getNumCtx(),
        system_prompt: systemPromptInput.value || "",
        hidden_continue: !!extra.hidden_continue,
        settings: currentSettings()
    };
    // Prepare through the server-owned job before opening the response stream.
    // Engine shutdown/startup must not interrupt a half-finished chat request.
    if (!model.startsWith('api/') || model === 'api/illama-local/deepseek-v4.1-flash-1017-xq-v3') {
      await InferenceNetwork.activate('local', model, text => {
        if (isCurrent() && !controller.signal.aborted) setStatus(text);
      }, {num_ctx: requestBody.num_ctx, num_predict: requestBody.num_predict});
    }
    if (controller.signal.aborted || !isCurrent()) {
      throw new DOMException('요청을 중지했습니다.', 'AbortError');
    }
    setStatus(requestBody.web_search ? 'search' : 'run');
    const res = await fetch("/chat", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      signal: controller.signal,
      body: JSON.stringify(requestBody)
    });
    const data = await readChatResponse(res, showDelta);
    if (!isCurrent()) return;
    if (frame !== null) { cancelAnimationFrame(frame); frame = null; }
    const returnedMessages = (data.messages || []).map(normalizeMessage);
    if (appending && returnedMessages.length > baseMessages.length) {
      const generated = returnedMessages[returnedMessages.length - 1];
      if (generated?.role === "assistant") {
        const base = baseMessages.slice(0, streamIndex + 1).map(normalizeMessage);
        const prev = base[streamIndex].content || "";
        const next = generated.content || "";
        base[streamIndex].content = prev + (prev && next ? "\n\n" : "") + next;
        base[streamIndex].math_artifacts = [...(base[streamIndex].math_artifacts || []), ...(generated.math_artifacts || [])].slice(-8);
        base[streamIndex].math_tool_results = [...(base[streamIndex].math_tool_results || []), ...(generated.math_tool_results || [])].slice(-12);
        base[streamIndex].generation_metrics = {...(generated.generation_metrics || {}), scope: 'continuation'};
        if (generated.thinking) {
          base[streamIndex].thinking += (base[streamIndex].thinking ? "\n\n--- CONTINUE ---\n\n" : "") + generated.thinking;
        }
        if (generated.search_results?.length) base[streamIndex].search_results = generated.search_results;
        messages = base;
      } else messages = returnedMessages;
    } else messages = returnedMessages;
    if (data.chat) {
      currentChatId = data.chat.id;
      safeLocalStorageSet(LAST_CHAT_KEY, currentChatId);
      currentRuntimeStats = data.chat.runtime_stats || data.runtime_stats || currentRuntimeStats;
      updateHeader(data.chat);
      renderGpuStatus();
    } else if (data.runtime_stats) {
      currentRuntimeStats = data.runtime_stats;
      renderGpuStatus();
    }
    completed = true;
    render(false);
    if (appending) await saveCurrentChat();
    await refreshChatsKeepCurrent();
    setStatus("ready");
  } catch (e) {
    if (!isCurrent()) return;
    if (frame !== null) { cancelAnimationFrame(frame); frame = null; }
    if (!completed && !receivedOutput) messages = baseMessages;
    render(false);
    if (!completed && receivedOutput) {
      await saveCurrentChat();
      await refreshChatsKeepCurrent();
    }
    if (e.name === "AbortError") {
      setStatus("aborted");
      addError("요청을 중지했다.");
    } else {
      setStatus("error");
      addError("요청 실패:\n" + e);
    }
  } finally {
    if (frame !== null) cancelAnimationFrame(frame);
    if (currentController === controller) {
      currentController = null;
      setSending(false);
    }
  }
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
}

async function initLocalConnections() {
  const api = async (path,method='GET',body) => {
    const response = await fetch(path,{method,headers:{'Content-Type':'application/json','X-Character-Chat':'1','X-API-Settings':'1'},body:body===undefined?undefined:JSON.stringify(body),cache:'no-store'});
    const data = await response.json();
    if(!response.ok)throw new Error(data.error||'연결 요청 실패');
    return data;
  };
  InferenceNetwork.init({localEngines:['illama'],modelOnlyEngines:['illama'],api,notify:text=>setStatus(text),onChange:()=>loadModels(),onSelectModel:chooseChatModel,getLoadOptions:()=>({num_ctx:getNumCtx(),num_predict:getNumPredict()})});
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


def _atomic_write_json(path, data):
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
                _normalize_index(_read_json(CHAT_INDEX_PATH))
                return
            except Exception:
                _archive_file(CHAT_INDEX_PATH, "chats_index_broken")
                _atomic_write_json(CHAT_INDEX_PATH, _rebuild_index_from_chat_files())
                return

        if LEGACY_CHAT_STORE_PATH.exists():
            _migrate_legacy_store()
            return

        _atomic_write_json(CHAT_INDEX_PATH, _rebuild_index_from_chat_files())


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
    return ATTACHMENTS_DIR / folder


def _classify_attachment(name, mime):
    mime = str(mime or "").lower()
    suffix = Path(str(name or "")).suffix.lower()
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


def compact_for_ollama(messages, chat_id=None):
    compact = []
    for msg in sanitize_messages(messages):
        role = msg["role"]
        if role not in ("user", "assistant", "system", "tool"):
            continue

        content = msg["content"]
        if role == 'assistant' and msg.get('math_tool_results'):
            content += '\n[이 답변에서 실행한 수학 도구 결과]\n' + json.dumps(msg['math_tool_results'], ensure_ascii=False)
        images = []
        attachment_notes = []

        for att in msg.get("attachments", []):
            path = _attachment_path(chat_id, att) if chat_id else None
            if not path or not path.exists():
                attachment_notes.append(f"[첨부 파일을 찾을 수 없음: {att.get('name', 'attachment')}]")
                continue

            kind = att.get("kind") or _classify_attachment(att.get("name"), att.get("mime"))
            if kind == "image":
                try:
                    images.append(base64.b64encode(path.read_bytes()).decode("ascii"))
                except Exception:
                    attachment_notes.append(f"[이미지 첨부 읽기 실패: {att.get('name', 'image')}]")
            elif kind == "text":
                try:
                    text = _read_text_attachment(path)
                    attachment_notes.append(
                        f"\n--- 첨부 파일: {att.get('name', 'text file')} ---\n{text}\n--- 첨부 끝 ---"
                    )
                except Exception:
                    attachment_notes.append(f"[텍스트 첨부 읽기 실패: {att.get('name', 'file')}]")
            elif kind == "pdf":
                text = _read_pdf_attachment(path)
                if text:
                    attachment_notes.append(
                        f"\n--- PDF 첨부: {att.get('name', 'document.pdf')} ---\n{text}\n--- PDF 첨부 끝 ---"
                    )
                else:
                    attachment_notes.append(
                        f"[PDF 첨부: {att.get('name', 'document.pdf')} — pypdf/PyPDF2가 없거나 텍스트 추출이 불가능함]"
                    )
            else:
                attachment_notes.append(
                    f"[첨부 파일: {att.get('name', 'attachment')} ({att.get('mime', 'application/octet-stream')}) — 바이너리 내용은 모델에 직접 전달되지 않음]"
                )

        if attachment_notes:
            content = (content + "\n\n" if content else "") + "\n".join(attachment_notes)

        item = {"role": role, "content": content}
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
        ][:MAX_ATTACHMENTS_PER_MESSAGE]

    return clean


def sanitize_messages(messages):
    if not isinstance(messages, list):
        return []
    cleaned = []
    for msg in messages:
        if isinstance(msg, dict):
            clean = sanitize_message(msg)
            if clean["content"].strip() or clean.get("attachments"):
                cleaned.append(clean)
    return cleaned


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


def list_chats():
    ensure_store()
    with STORE_LOCK:
        index = _read_index_unlocked()
        chats = list(index.get("chats", {}).values())
    for chat in chats:
        chat["model"] = local_inference().nodes.resolve_model("local", chat.get("model", ""))
    return sorted(chats, key=lambda c: c.get("updated_at", ""), reverse=True)


def get_chat(chat_id):
    if not chat_id:
        return None
    ensure_store()
    chat_id = str(chat_id)
    with STORE_LOCK:
        index = _read_index_unlocked()
        meta = index.get("chats", {}).get(chat_id)
        if not meta:
            return None
        path = CHATS_DIR / Path(meta.get("file", _safe_chat_filename(chat_id))).name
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
        # 본문 파일을 먼저 확정한다. 중간에 종료되어도 기존 인덱스는 유효하다.
        _atomic_write_json(CHATS_DIR / file_name, chat)
        index = _read_index_unlocked()
        index["chats"][chat_id] = _chat_metadata(chat, file_name)
        _atomic_write_json(CHAT_INDEX_PATH, index)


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
        meta = index.get("chats", {}).pop(chat_id, None)
        if not meta:
            return False

        # 먼저 목록에서 제거한다. 파일 삭제가 실패해도 UI에 유령 채팅이 남지 않는다.
        _atomic_write_json(CHAT_INDEX_PATH, index)
        path = CHATS_DIR / Path(meta.get("file", _safe_chat_filename(chat_id))).name
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        try:
            shutil.rmtree(_attachment_dir(chat_id), ignore_errors=True)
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
    lambda model: _backend_json(OLLAMA_BASE_URL, "/api/show", {"model": model}, timeout=8),
    API_PROVIDERS)


def _strata_chat_request(payload):
    messages = []
    for message in payload.get("messages", []):
        if message.get("images"):
            raise ValueError("현재 연결한 Strata 모델은 이미지 입력을 지원하지 않습니다.")
        messages.append({key: value for key, value in message.items()
                         if key in ("role", "content", "name", "tool_calls", "tool_call_id")})
    options = payload.get("options") or {}
    requested_output = int(options.get("num_predict", 4096))
    request = {
        "model": payload["model"][len(STRATA_MODEL_PREFIX):],
        "messages": messages,
        "stream": False,
        "max_tokens": max(0, requested_output),
        **reasoning_effort(payload.get("think"))
    }
    for key in ("temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty", "frequency_penalty"):
        if key in options:
            request[key] = options[key]
    for source, target in (("repeat_penalty", "repetition_penalty"), ("repeat_last_n", "penalty_last_n")):
        if source in options:
            request[target] = options[source]
    output_format = payload.get("format")
    if isinstance(output_format, dict):
        request["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "chat_response", "schema": output_format, "strict": True}}
    elif output_format == "json":
        request["response_format"] = {"type": "json_object"}
    return request


def _strata_chat_json(payload, timeout):
    request = _strata_chat_request(payload)
    result = _backend_json(STRATA_BASE_URL, "/v1/chat/completions", request, timeout)
    choices = result.get("choices") or []
    if not choices or not isinstance(choices[0].get("message"), dict):
        raise ValueError("Strata가 올바른 채팅 응답을 반환하지 않았습니다.")
    message = choices[0]["message"]
    response = {
        "model": payload["model"], "done": True, "backend": "strata",
        "message": {"role": "assistant", "content": message.get("content") or "",
                    "thinking": message.get("reasoning_content") or ""}
    }
    usage = result.get("usage") or {}
    for source, target in (("prompt_tokens", "prompt_eval_count"), ("completion_tokens", "eval_count")):
        if type(usage.get(source)) is int:
            response[target] = usage[source]
    timings = result.get("timings") or {}
    for source, target in (("prompt_ms", "prompt_eval_duration"), ("predicted_ms", "eval_duration")):
        if isinstance(timings.get(source), (int, float)):
            response[target] = int(timings[source] * 1_000_000)
    response.update(openai_metrics(result))
    return response


def _get_model_backend(path, payload=None, timeout=600):
    """Keep the app's transport contract while routing Strata models to OpenAI API."""
    if path == "/api/chat" and payload and is_api_model(payload.get("model")):
        return API_PROVIDERS.chat(payload, timeout)
    if path == "/api/chat" and payload and str(payload.get("model", "")).startswith(STRATA_MODEL_PREFIX):
        try:
            return _strata_chat_json(payload, timeout)
        except urllib.error.URLError as error:
            if isinstance(error, urllib.error.HTTPError):
                raise
            raise RuntimeError("Strata에 연결할 수 없습니다. AI\\Strata\\Start-IQ3-262K.cmd를 실행해 주세요.") from error
    if path in ("/api/tags", "/api/ps") and payload is None:
        models, errors = [], []
        connected = False
        try:
            models.extend({**m, "backend": "ollama"} for m in _backend_json(OLLAMA_BASE_URL, path, timeout=min(timeout, 3)).get("models", []))
            connected = True
        except (OSError, ValueError) as error:
            errors.append(str(error))
        try:
            if path == "/api/tags":
                data = _backend_json(STRATA_BASE_URL, "/v1/models", timeout=min(timeout, 2))
                models.extend({"name": STRATA_MODEL_PREFIX + model["id"],
                               "model": STRATA_MODEL_PREFIX + model["id"], "backend": "strata",
                               "details": {"context_length": model.get("meta", {}).get("n_ctx", 262144)}}
                              for model in data.get("data", []) if model.get("id"))
            else:
                health = _backend_json(STRATA_BASE_URL, "/health", timeout=min(timeout, 2))
                if health.get("loaded") and health.get("model"):
                    models.append({"name": STRATA_MODEL_PREFIX + health["model"],
                                   "model": STRATA_MODEL_PREFIX + health["model"], "backend": "strata",
                                   "context_length": health.get("max_context")})
            connected = True
        except (OSError, ValueError) as error:
            errors.append(str(error))
        if path == "/api/tags":
            api_models = API_PROVIDERS.model_listing()
            models.extend(api_models["models"])
            connected = connected or bool(api_models["models"])
        if not connected:
            raise RuntimeError("모델 서버에 연결할 수 없습니다: " + " / ".join(errors))
        return {"models": models}
    return _backend_json(OLLAMA_BASE_URL, path, payload, timeout)


def local_inference():
    global LOCAL_INFERENCE
    with LOCAL_INFERENCE_LOCK:
        if LOCAL_INFERENCE is None:
            LOCAL_INFERENCE = LocalInference(DATA_DIR, _get_model_backend, STRATA_BASE_URL, OLLAMA_BASE_URL)
    return LOCAL_INFERENCE


def get_ollama_json(path, payload=None, timeout=600):
    return local_inference().request(path, payload, timeout)


def stream_chat(payload, timeout=600, progress=None):
    yield from local_inference().stream(payload, _stream_model_backend, timeout, progress)


def stream_with_math_tools(payload, chat_id, enabled, timeout=600, progress=None):
    invoke=lambda request: stream_chat(request,timeout=timeout,progress=progress)
    if enabled:
        yield from math_tools.stream(payload,invoke,_attachment_dir(chat_id)/'math',progress)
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

def _strata_stream_metadata(result):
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
    """Yield Ollama-shaped deltas, closing the upstream socket on cancellation."""
    if is_api_model(payload.get("model")):
        yield from API_PROVIDERS.stream(payload, timeout)
        return
    strata = str(payload.get("model", "")).startswith(STRATA_MODEL_PREFIX)
    wire = _strata_chat_request(payload) if strata else dict(payload)
    wire["stream"] = True
    if strata:
        wire["stream_options"] = {"include_usage": True}
    url = (STRATA_BASE_URL + "/v1/chat/completions" if strata else OLLAMA_BASE_URL + "/api/chat")
    req = urllib.request.Request(url, data=json.dumps(wire, ensure_ascii=False).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as response:
        if not strata:
            for line in response:
                if not line.strip():
                    continue
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise RuntimeError(str(chunk["error"]))
                yield chunk
                if chunk.get("done"):
                    return
        else:
            metadata = {}
            finished = False
            for event in _sse_events(response):
                if event is None:
                    yield {"message": {}, "done": False}
                    continue
                if event == "[DONE]":
                    if not finished:
                        raise RuntimeError("Strata 스트림이 완료 정보 없이 종료되었습니다.")
                    yield {"message": {}, "done": True, **metadata}
                    return
                chunk = json.loads(event)
                if chunk.get("error"):
                    error = chunk["error"]
                    raise RuntimeError(str(error.get("message", error) if isinstance(error, dict) else error))
                metadata.update(_strata_stream_metadata(chunk))
                choices = chunk.get("choices") or []
                choice = choices[0] if choices else {}
                delta = choice.get("delta") or {}
                if choice.get("finish_reason") is not None:
                    finished = True
                yield {"message": {"content": delta.get("content") or "",
                                   "thinking": delta.get("reasoning_content") or ""},
                       "done": False, **metadata}
    raise RuntimeError("모델 응답 스트림이 완료되기 전에 연결이 종료되었습니다.")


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
                                 "active_inference": LOCAL_INFERENCE.active if LOCAL_INFERENCE else 0})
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

    def do_GET(self):
        parsed=urllib.parse.urlsplit(self.path)
        if parsed.path.startswith('/math-web/'):
            relative=urllib.parse.unquote(parsed.path[len('/math-web/'):]);target=(MATH_WEB_DIR/relative).resolve()
            if not target.is_relative_to(MATH_WEB_DIR.resolve()) or not target.is_file() or target.suffix not in ('.js','.css','.woff2'):
                self.send_error(404);return
            raw=target.read_bytes();mime={'.js':'application/javascript','.css':'text/css','.woff2':'font/woff2'}[target.suffix]
            self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(raw)));self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(raw);return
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
            json_response(self, THINKING_REGISTRY.get(model, refresh=params.get("refresh") == ["1"]))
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
                            "modified_at": m.get("modified_at")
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

        if self.path.startswith("/chat_session"):
            try:
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                chat_id = qs.get("id", [""])[0]
                chat = get_chat(chat_id)
                if not chat:
                    json_response(self, {"error": "chat not found"}, status=404)
                    return
                json_response(self, {"chat": chat})
            except Exception as e:
                json_response(self, {"error": str(e)}, status=500)
            return

        self.send_error(404)

    def do_POST(self):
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
                chat = get_chat(chat_id) if chat_id else None
                if not chat:
                    json_response(self, {"error": "chat not found"}, status=404)
                    return

                messages = sanitize_messages(data.get("messages", []))
                chat["messages"] = messages
                chat["model"] = str(data.get("model", "") or chat.get("model", ""))
                if isinstance(data.get("settings"), dict):
                    chat["settings"] = data.get("settings")
                if not chat.get("custom_title", False):
                    chat["title"] = make_title(messages)
                chat["updated_at"] = now_iso()
                save_chat(chat)
                json_response(self, {"chat": chat})
            except Exception as e:
                json_response(self, {"error": str(e)}, status=500)
            return

        if self.path == "/chat":
            streaming = False

            def chat_error(error):
                # Preserve the failure without storing prompts, provider keys or headers.
                try:
                    from runtime_process import rotate_log
                    path = DATA_DIR / "runtime-errors.jsonl"
                    rotate_log(path)
                    with path.open("a", encoding="utf-8") as log:
                        log.write(json.dumps({"time": now_iso(), "error": str(error)[:2000]}, ensure_ascii=False) + "\n")
                except OSError:
                    pass
                if streaming:
                    try:
                        stream_event(self, {"type": "error", "error": str(error)})
                    except OSError:
                        pass
                else:
                    json_response(self, {"error": str(error)}, status=500)

            try:
                data = get_request_json(self)

                chat_id = data.get("chat_id")
                chat = get_chat(chat_id) if chat_id else None
                if not chat:
                    chat = create_chat(
                        model=str(data.get("model", "") or ""),
                        settings=data.get("settings") if isinstance(data.get("settings"), dict) else None
                    )

                model = str(data.get("model", "") or chat.get("model", ""))
                model = local_inference().nodes.resolve_model("local", model)
                messages = sanitize_messages(data.get("messages", []))
                selection = data.get("thinking_selection")
                think = (selected_value(THINKING_REGISTRY.get(model), selection) if selection is not None
                         else data.get("think", False))
                if think is not None and type(think) is not bool and not isinstance(think, str):
                    raise ValueError("사고 단계 형식이 올바르지 않습니다.")
                web_search_enabled = bool(data.get("web_search", False))
                math_tools_enabled = True  # Tools are automatically available; legacy chat switches do not disable them.
                hidden_continue = bool(data.get("hidden_continue", False))
                system_prompt = str(data.get("system_prompt", "") or "").strip()
                try:
                    output_ctx = int(data.get("output_ctx", data.get("num_predict", 4096)))
                except Exception:
                    output_ctx = 4096
                output_ctx = max(128, min(output_ctx, 32768))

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
                    json_response(self, {"error": "model is required"}, status=400)
                    return

                if not messages:
                    json_response(self, {"error": "messages must be a non-empty list"}, status=400)
                    return

                search_results = []
                ollama_messages = compact_for_ollama(messages, chat_id=chat.get("id"))

                if web_search_enabled:
                    query = find_last_user_query(messages)
                    if query:
                        search_results = ollama_web_search(query, max_results=5)
                        if search_results:
                            search_context = build_search_context(search_results)
                            ollama_messages = [
                                {
                                    "role": "system",
                                    "content": (
                                        "사용자가 인터넷 검색을 허용했다. "
                                        "다음 검색 결과를 최신 정보 참고용으로 사용할 수 있다. "
                                        "검색 결과를 사용한 경우 URL을 답변에 포함하라."
                                    )
                                },
                                {
                                    "role": "user",
                                    "content": search_context
                                }
                            ] + ollama_messages

                if hidden_continue:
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

                if system_prompt:
                    ollama_messages = [
                        {
                            "role": "system",
                            "content": system_prompt
                        }
                    ] + ollama_messages

                payload = {
                    "model": model,
                    "messages": ollama_messages,
                    "think": think,
                    "stream": False,
                    "options": {
                        "num_predict": num_predict,
                        "num_ctx": num_ctx
                    }
                }

                if think is None:
                    payload.pop("think", None)
                if model.startswith("api/") and selection is not None:
                    payload["thinking_selection"] = selection

                inference_started = time.perf_counter()
                if data.get("stream") is True:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache, no-transform")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    streaming = True
                    stream_event(self, {"type": "start", "chat_id": chat["id"],
                                        "search_results": search_results})
                    content_parts, thinking_parts, result = [], [], {}
                    with closing(stream_with_math_tools(payload, chat["id"], math_tools_enabled, timeout=600, progress=lambda state: stream_event(self, {"type": "progress", **state}))) as chunks:
                        for chunk in chunks:
                            delta = chunk.get("message") or {}
                            content = delta.get("content") or ""
                            reasoning = delta.get("thinking") or ""
                            content_parts.append(content)
                            thinking_parts.append(reasoning)
                            result.update({key: value for key, value in chunk.items() if key != "message"})
                            stream_event(self, {"type": "delta" if content or reasoning else "artifacts" if "math_artifacts" in chunk else "ping",
                                                "content": content, "thinking": reasoning,
                                                **({"math_artifacts":clean_math_artifacts(chunk["math_artifacts"]),
                                                    "math_tool_results":clean_math_results(chunk.get("math_tool_results"))}
                                                   if "math_artifacts" in chunk else {})})
                    result["message"] = {"content": "".join(content_parts),
                                         "thinking": "".join(thinking_parts)}
                else:
                    result = math_chat_json(payload,chat["id"],True,600) if math_tools_enabled else get_ollama_json("/api/chat", payload=payload, timeout=600)
                inference_seconds = max(0.0, time.perf_counter() - inference_started)

                message = result.get("message", {})
                reply = message.get("content", "") or ""
                thinking = message.get("thinking", "") or ""

                if not thinking:
                    fallback_thinking, fallback_reply = split_think_tags(reply)
                    if fallback_thinking:
                        thinking = fallback_thinking
                        reply = fallback_reply

                assistant_msg = {
                    "role": "assistant",
                    "math_artifacts": clean_math_artifacts(result.get("math_artifacts")),
                    "math_tool_results": clean_math_results(result.get("math_tool_results")),
                    "content": reply,
                    "thinking": thinking,
                    "search_results": search_results,
                    "generation_metrics": generation_metrics(result)
                }

                messages.append(assistant_msg)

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

                context_tokens = prompt_tokens + generated_tokens
                chat["runtime_stats"] = {
                    "last_inference_seconds": round(inference_seconds, 3),
                    "context_tokens": context_tokens if context_tokens > 0 else None,
                    "prompt_tokens": prompt_tokens, "output_tokens": generated_tokens,
                    "cached_input_tokens": result.get("prompt_eval_cached_count")
                }
                chat["updated_at"] = now_iso()
                save_chat(chat)

                response = {
                    "reply": reply,
                    "thinking": thinking,
                    "search_results": search_results,
                    "messages": messages,
                    "runtime_stats": chat.get("runtime_stats", {}),
                    "chat": chat
                }
                if streaming:
                    stream_event(self, {"type": "done", **response})
                else:
                    json_response(self, response)

            except urllib.error.HTTPError as e:
                try:
                    detail = e.read().decode("utf-8")
                except Exception:
                    detail = str(e)
                chat_error(detail)

            except (ConnectionRefusedError, socket.timeout) as e:
                chat_error(f"Model server connection failed: {e}")

            except (BrokenPipeError, ConnectionResetError):
                pass

            except Exception as e:
                chat_error(e)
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
                deleted = delete_chat(chat_id)
                json_response(self, {"deleted": deleted})
            except Exception as e:
                json_response(self, {"error": str(e)}, status=500)
            return

        self.send_error(404)


if __name__ == "__main__":
    import runpy, sys
    app_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(app_root))
    runpy.run_path(str(app_root / "illama.py"), run_name="__main__")
