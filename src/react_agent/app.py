# mypy: disable-error-code="no-untyped-def,misc"

"""FastHTML-based chat interface for the LangGraph agent.

This module implements a real-time chat interface using FastHTML components and Server-Sent Events (SSE)
for streaming responses. It maintains conversation history and supports multiple chat threads per user.

Mostly based on: https://github.com/AnswerDotAI/fasthtml-example/blob/main/04_sse/sse_chatbot.py

Note: the JS / CSS in this was largely vibe-coded. The main **point** of this repo is
to show that you can add custom routes to a langgraph deployment so you can do things like
stream responses or add a custom UI.
"""

import json
import os
import threading
import uuid
from datetime import datetime
from typing import Any, AsyncGenerator, Dict
from urllib.parse import urlencode

from fasthtml.common import (  # type: ignore
    H2,
    A,
    Button,
    Details,
    Div,
    FastHTML,
    File,
    Form,
    H3,
    Input,
    Label,
    Link,
    Option,
    Script,
    Select,
    Span,
    Style,
    Summary,
    Table,
    Tbody,
    Td,
    Textarea,
    Th,
    Thead,
    Title,
    Tr,
)
from fasthtml.core import Request  # type: ignore
from langgraph_sdk import get_client
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, RedirectResponse, StreamingResponse

from react_agent import auth, db, rag  # 业务层：账号/数据/检索
from react_agent.ratelimit import rate_limited  # 分布式限流（Redis）

db.init_db()  # 幂等建表（app 单独加载时也能保证表存在）

# Initialize the LangGraph client
langgraph_client = get_client()

if not os.getenv("OPENAI_API_KEY"):
    print("⚠️  未检测到 OPENAI_API_KEY：DeepSeek 模型调用将失败。请设置该环境变量或写入 .env 后再启动应用。")

# 发送限流：改造后走 Redis（多实例共享配额）。
# 改造前是模块级 dict[user_id] -> [timestamp]，只在本进程内存里，
# 多实例部署下各实例独立计数 → 4 实例 × 10 条配额 = 实际放行 40 条。
# 现在由 ratelimit.rate_limited() 用 Redis ZSET + Lua 实现全局精确限流，
# Redis 不可用时自动降级为进程内限流（保可用性）。
_SEND_RATE_LIMIT = int(os.getenv("SEND_RATE_LIMIT", "10"))  # 窗口内最大条数
_SEND_RATE_WINDOW = float(os.getenv("SEND_RATE_WINDOW", "60.0"))  # 秒


def _rate_limited(user_id: str) -> float:
    """滑动窗口限流（Redis 版，多实例共享）。

    返回「还需等待的秒数」：0 表示未限流（且本次已计入窗口），>0 表示被限流，
    前端可据此告诉用户大概还要等多久（避免只给一句"请稍后再试"）。
    """
    return rate_limited(user_id)


def _log(msg: str) -> None:
    """轻量告警日志：把被兜底吞掉的异常/降级原因打印出来，避免“静默失败”。"""
    try:
        print(f"[agent] {msg}", flush=True)
    except Exception:  # noqa: BLE001
        pass


def _friendly_error(exc: Exception) -> tuple[str, bool]:
    """把底层异常映射为面向用户的友好文案，避免直接把 400/500 抛给用户。

    返回 (友好提示, 是否建议重试)。原始异常细节仍保留在 detail 字段里，
    前端可折叠展示，便于排查又不吓到普通用户。
    """
    raw = f"{type(exc).__name__}: {exc}"
    low = raw.lower()
    if "recursion" in low:
        return ("这次任务步骤太多、被安全中止了。可以换个更具体的说法，或点“重试”再来一次。", True)
    if "timeout" in low or "timed out" in low:
        return ("模型响应超时了，可能是网络或服务繁忙。稍等片刻后点“重试”即可。", True)
    if "429" in low or "rate limit" in low or "too many requests" in low:
        return ("请求太频繁被限流了，稍等片刻再点“重试”。", True)
    if "insufficient" in low or "quota" in low or "balance" in low or "欠费" in raw:
        return ("模型额度不足或欠费，请联系管理员检查 API 配置。", False)
    if "401" in low or "invalid api key" in low or "authentication" in low or "unauthorized" in low:
        return ("模型鉴权失败（API Key 无效或过期），请联系管理员检查配置。", False)
    if "400" in low or "bad request" in low:
        return ("请求被模型拒绝了（可能是上下文过长或参数异常）。点“重试”可再试一次。", True)
    if "connect" in low or "network" in low or "unreachable" in low:
        return ("连接模型服务失败，请检查网络后点“重试”。", True)
    if any(code in low for code in ("500", "502", "503", "504")):
        return ("模型服务暂时不可用，稍后点“重试”即可。", True)
    return ("生成过程中出错了。点“重试”可以再来一次。", True)


def _js_string(value: str) -> str:
    """把字符串编码为可安全嵌入 <script> 的 JS 字符串字面量。

    用 json.dumps 产生合法 JS 字符串，并把 '</' 转义为 '<\\/'，防止用户文本中的
    '</script>' 提前闭合脚本标签（XSS / 语法破坏）。
    """
    return json.dumps(value or "", ensure_ascii=False).replace("</", "<\\/")


# Define HTML headers for styling and client-side functionality
sselink = Script(src="https://unpkg.com/htmx-ext-sse@2.2.1/sse.js")
markedlink = Script(src="https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js")
dompurifylink = Script(src="https://cdn.jsdelivr.net/npm/dompurify@3.1.6/dist/purify.min.js")
# Add custom styles
custom_styles = Script(
    """
document.addEventListener('DOMContentLoaded', function() {
    
    // Add animation to chat messages
    const observer = new MutationObserver((mutations) => {
        mutations.forEach(mutation => {
            if (mutation.type === 'childList') {
                mutation.addedNodes.forEach(node => {
                    if (node.nodeType === 1 && (node.id.startsWith('chat-message-') || node.classList.contains('chat'))) {
                        node.style.opacity = '0';
                        node.classList.add('animate-fadeIn');
                    }
                });
            }
        });
    });
    
    const chatlist = document.getElementById('chatlist');
    if (chatlist) {
        observer.observe(chatlist, { childList: true, subtree: true });
    }
    
    // Resizable sidebar
    let isResizing = false;
    let sidebar = null;
    
    function initResizer() {
        console.log('Initializing resizer');
        const resizer = document.getElementById('sidebar-resizer');
        sidebar = document.getElementById('sidebar');
        
        if (!resizer || !sidebar) {
            console.error('Resizer or sidebar elements not found');
            return;
        }
        
        console.log('Resizer and sidebar found', resizer, sidebar);
        
        // Load saved width from localStorage
        const savedWidth = localStorage.getItem('sidebar-width');
        if (savedWidth) {
            sidebar.style.width = savedWidth;
        }
        
        // Mouse events for desktop
        resizer.addEventListener('mousedown', function(e) {
            isResizing = true;
            document.body.classList.add('select-none', 'cursor-col-resize');
            document.addEventListener('mousemove', handleMouseMove);
            document.addEventListener('mouseup', stopResize);
            e.preventDefault();
            console.log('Mouse down on resizer');
        });
        
        // Touch events for mobile
        resizer.addEventListener('touchstart', function(e) {
            isResizing = true;
            document.body.classList.add('select-none');
            document.addEventListener('touchmove', handleTouchMove);
            document.addEventListener('touchend', stopResize);
            e.preventDefault();
            console.log('Touch start on resizer');
        });
    }
    
    function handleMouseMove(e) {
        if (!isResizing || !sidebar) return;
        console.log('Mouse move while resizing', e.clientX);
        const width = Math.max(200, Math.min(500, e.clientX));
        sidebar.style.width = width + 'px';
        localStorage.setItem('sidebar-width', width + 'px');
    }
    
    function handleTouchMove(e) {
        if (!isResizing || !sidebar || !e.touches[0]) return;
        console.log('Touch move while resizing', e.touches[0].clientX);
        const width = Math.max(200, Math.min(500, e.touches[0].clientX));
        sidebar.style.width = width + 'px';
        localStorage.setItem('sidebar-width', width + 'px');
    }
    
    function stopResize() {
        if (isResizing) {
            console.log('Stopping resize');
            isResizing = false;
            document.body.classList.remove('select-none', 'cursor-col-resize');
            document.removeEventListener('mousemove', handleMouseMove);
            document.removeEventListener('touchmove', handleTouchMove);
            document.removeEventListener('mouseup', stopResize);
            document.removeEventListener('touchend', stopResize);
        }
    }
    
    // Override default textarea Enter behavior globally
    document.addEventListener('keydown', function(e) {
        if (e.target.id === 'msg-input-div') {
            if (e.key === 'Enter') {
                if (e.shiftKey) {
                    // Allow Shift+Enter to insert a newline
                    // Let the event continue
                } else {
                    // Regular Enter should submit the form
                    e.preventDefault();
                    e.stopPropagation();
                    const submitButton = document.getElementById('send-button');
                    if (submitButton) {
                        submitButton.click();
                    }
                    return false;
                }
            }
        }
    }, true); // Using capturing phase to intercept before default behavior
    
    // Handle Shift+Enter for multi-line input
    function setupChatInput() {
        const chatInputDiv = document.getElementById('msg-input-div');
        const hiddenInput = document.getElementById('msg-input');
        
        if (!chatInputDiv || !hiddenInput) {
            console.error('Chat input elements not found');
            return;
        }
        
        // Transfer content to hidden input on any change
        chatInputDiv.addEventListener('input', function() {
            hiddenInput.value = this.innerText;
        });
        
        // Handle key events
        chatInputDiv.addEventListener('keydown', function(e) {
            if (e.key === 'Enter') {
                if (e.shiftKey) {
                    // Allow default behavior for Shift+Enter (new line)
                    return true;
                } else {
                    // Prevent default behavior for regular Enter
                    e.preventDefault();
                    
                    // Only submit if there's content
                    if (this.innerText.trim()) {
                        // Transfer content to hidden input
                        hiddenInput.value = this.innerText.trim();
                        
                        // Click the submit button
                        const submitButton = document.getElementById('send-button');
                        if (submitButton) {
                            submitButton.click();
                        }
                        
                        // Clear the contenteditable div
                        this.innerText = '';
                    }
                    return false;
                }
            }
        });
    }
    
    // Initialize chat input handling with a retry mechanism
    function initChatInputWithRetry(attempts = 0) {
        if (attempts > 5) return; // Give up after 5 attempts
        
        if (document.getElementById('msg-input-div')) {
            setupChatInput();
        } else {
            // Retry after a delay
            setTimeout(() => initChatInputWithRetry(attempts + 1), 100);
        }
    }
    
    // Make sure the DOM is fully loaded before initializing
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', () => {
            initResizer();
            initChatInputWithRetry();
        });
    } else {
        // If DOMContentLoaded has already fired, run immediately
        setTimeout(() => {
            initResizer();
            initChatInputWithRetry();
        }, 100);
    }
})
"""
)
fonts = Link(
    rel="stylesheet",
    href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap",
)
md_renderer = Script(
    """
function renderMarkdownContent() {
  if (!window.marked) return;
  const purify = window.DOMPurify || null;
  document.querySelectorAll('.markdown-content').forEach((el) => {
    if (el.dataset.rendered) return;
    let html = marked.parse(el.textContent, { breaks: true });
    if (purify) html = purify.sanitize(html);
    el.innerHTML = html;
    el.dataset.rendered = '1';
  });
}
document.addEventListener('DOMContentLoaded', renderMarkdownContent);
document.addEventListener('htmx:afterSwap', renderMarkdownContent);
"""
)
design_css = r"""
/* ===========================================================
   Agent Console · Apple Glass 界面
   设计令牌 + 亮/暗主题 (自动跟随系统 + 手动切换)
   =========================================================== */
/* 全局盒模型：移除 Tailwind CDN 时连带丢了它的 border-box reset，
   这里补回，避免 height:100%+padding 溢出（content-box 会让
   侧栏/合成器等撑破容器、裁掉底部元素）。 */
*, *::before, *::after{ box-sizing:border-box; }
:root{
  --brand-purple:#9C3EE8; --brand-green:#02AB55; --brand-gold:#F5A623;
  --brand-blue:#3aa0ff;  --brand-red:#FF5F57;
  --ink-rgba:28,28,34;                /* 玻璃表面/文字 based rgba (light) */
  --canvas-l1:#eef0f6; --canvas-l2:#f8f9ff;
  --text-1:#1c1c22; --text-2:#7c7c86; --text-3:#9b9ba6;
  --glass-1:linear-gradient(150deg,rgba(255,255,255,.72),rgba(255,255,255,.40));
  --glass-2:linear-gradient(150deg,rgba(255,255,255,.55),rgba(255,255,255,.28));
  --glass-brd:rgba(255,255,255,.65);
  --glass-brd-soft:rgba(28,28,34,.10);
  --glass-hi:inset 0 1px 0 rgba(255,255,255,.85);
  --shadow-1:0 10px 30px -12px rgba(28,28,34,.18);
  --shadow-2:0 30px 60px -20px rgba(28,28,34,.28);
  --user-bg:linear-gradient(160deg,rgba(160,110,255,.30),rgba(156,62,232,.20));
  --user-brd:rgba(176,109,255,.40);
  --ai-bg:linear-gradient(160deg,rgba(2,171,85,.12),rgba(2,171,85,.06));
  --ai-brd:rgba(2,171,85,.32);
}
[data-theme="dark"]{
  --ink-rgba:255,255,255;
  --canvas-l1:#0b0b0f; --canvas-l2:#12121c;
  --text-1:#f5f5f7; --text-2:#a6a6b0; --text-3:#8b8b94;
  /* 暗色玻璃必须用「深色半透明」，不能用白玻璃：
     白玻璃叠在近黑画布上会形成整块浅灰面板 + 亮边线（左侧闪烁线），
     且会把后面彩色光斑透进卡片、让白字发糊。 */
  --glass-1:linear-gradient(150deg,rgba(30,30,44,.90),rgba(20,20,33,.86));
  --glass-2:linear-gradient(150deg,rgba(32,32,47,.93),rgba(22,22,36,.89));
  --glass-brd:rgba(255,255,255,.18);
  --glass-brd-soft:rgba(255,255,255,.14);
  --glass-hi:inset 0 1px 0 rgba(255,255,255,.10);
  --shadow-1:0 10px 30px -12px rgba(0,0,0,.6);
  --shadow-2:0 30px 60px -20px rgba(0,0,0,.7);
  --user-bg:linear-gradient(160deg,rgba(156,62,232,.42),rgba(156,62,232,.24));
  --user-brd:rgba(176,109,255,.5);
  --ai-bg:linear-gradient(160deg,rgba(2,171,85,.18),rgba(2,171,85,.08));
  --ai-brd:rgba(2,171,85,.4);
}
/* 手动切主题时也要同步 color-scheme：否则 <button> 等表单控件仍用 UA 的
   ButtonText（黑色），在暗色玻璃上就是黑字，看不清。 */
:root[data-theme="dark"]{ color-scheme:dark; }
:root[data-theme="light"]{ color-scheme:light; }
@media (prefers-color-scheme: dark){
  :root:not([data-theme]){ color-scheme:dark; }
}

.agent-root, body{
  color:var(--text-1);
  -webkit-font-smoothing:antialiased;
  font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","SF Pro Text",system-ui,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
}
/* 显式重置 html/body 默认 margin/padding。
   用 !important 是兜底——之前一轮按普通优先级写 margin:0 仍不生效（DevTools
   显示 body 实际 margin 是 "8px 2304px 2304px 0px"），怀疑有未发现的覆盖源
   或 UA 解析异常，强制优先级最稳。同时归零 padding、box-sizing，让任何继承
   关系下都从 0 开始算布局。 */
html, body{ margin:0 !important; padding:0 !important; box-sizing:border-box !important; }
html{ height:100%; width:100%; overflow:hidden; }
body{ min-height:100%; width:100%; max-width:100vw; overflow:hidden; overscroll-behavior:none; }
/* ambient blobs */
.agent-blobs{ position:fixed; inset:0; overflow:hidden; pointer-events:none; z-index:0; }
.agent-blobs i,.agent-blobs span{ position:absolute; border-radius:50%; filter:blur(70px); opacity:.5; }
.agent-blobs .b1{ width:40vw;height:40vw;left:-8%;top:4%;background:radial-gradient(circle,#9C3EE8bb,#9C3EE800 68%); }
.agent-blobs .b2{ width:44vw;height:44vw;right:-10%;top:12%;background:radial-gradient(circle,#02AB55bb,#02AB550500 68%); }
.agent-blobs .b3{ width:32vw;height:32vw;left:22%;bottom:-14%;background:radial-gradient(circle,#F5A62388,#F5A62300 68%); }
/* ==========================================================================
   LAYOUT 防御墙（防止 flex/grid/fixed 子项撑破根容器，并固定根容器占满视口）
   - .agent-root 用 fixed + inset:0 占满 viewport，脱离任何文档流特殊性。
   - .agent-body 只负责横向 flex 排布（sidebar / resizer / main），不再管高度。
   - 所有 flex 横向父项都加 min-width:0，确保内部内容超出时不会撑爆父。
   ========================================================================== */
.agent-root{
  position:fixed !important; inset:0 !important; width:100vw !important; height:100vh !important;
  max-width:100vw !important; max-height:100vh !important; overflow:hidden !important;
  margin:0 !important; padding:0 !important;
  display:flex; flex-direction:column;
  z-index:1;
}
.agent-body{
  position:relative !important; flex:1 1 auto !important; min-height:0 !important; min-width:0 !important;
  width:100% !important; height:100% !important; max-width:100vw !important;
  display:flex; flex-direction:row; overflow:hidden !important;
  margin:0 !important; padding:0 !important;
  background:linear-gradient(135deg,var(--canvas-l1),var(--canvas-l2)); }
#sidebar{ width:300px; min-width:200px; flex:none; }
.agent-sidebar{ height:100%; width:100%; display:flex; flex-direction:column; padding:16px; min-height:0; min-width:0; background:var(--glass-1); -webkit-backdrop-filter:blur(20px) saturate(160%); backdrop-filter:blur(20px) saturate(160%); }
.agent-resizer{ width:6px; cursor:col-resize; flex:none; background:rgba(28,28,34,.06); transition:background .2s; }

/* ---------- glass primitives ---------- */
.glass{
  position:relative;
  background:var(--glass-1);
  -webkit-backdrop-filter:blur(26px) saturate(170%); backdrop-filter:blur(26px) saturate(170%);
  border:1px solid var(--glass-brd);
  box-shadow:var(--shadow-2), var(--glass-hi);
}
.glass-soft{
  background:var(--glass-2);
  border:1px solid var(--glass-brd-soft);
  border-top-color:rgba(var(--ink-rgba),.05);
  -webkit-backdrop-filter:blur(12px) saturate(150%); backdrop-filter:blur(12px) saturate(150%);
}

/* ---------- sidebar ---------- */
#sidebar{ width:300px; min-width:200px; flex:none; }
.agent-sidebar{ height:100%; width:100%; display:flex; flex-direction:column; padding:16px; min-height:0; background:var(--glass-1); -webkit-backdrop-filter:blur(20px) saturate(160%); backdrop-filter:blur(20px) saturate(160%); }
.agent-brand{ display:flex; align-items:center; gap:11px; padding:2px 4px 14px; }
.agent-orb{ width:34px;height:34px;border-radius:11px;display:grid;place-items:center;font-size:17px;color:#fff;flex:none;
  background:linear-gradient(140deg,#9C3EE8,#02AB55); box-shadow:0 10px 22px -8px rgba(156,62,232,.8); }
.agent-brand b{ font-size:.98rem; letter-spacing:-.01em; }
.agent-brand small,.agent-brand-sub{ display:block; font-size:.66rem; color:var(--text-3); font-weight:400; }
.agent-new{ display:flex;align-items:center;justify-content:center;gap:8px;padding:11px;margin-bottom:14px;border:none;border-radius:14px;font-size:.85rem;font-weight:600;color:#fff;cursor:pointer;
  background:linear-gradient(135deg,#9C3EE8,#02AB55); box-shadow:0 8px 18px -10px rgba(156,62,232,.55); }
.agent-new:hover{ filter:brightness(1.08); }
.agent-search{ display:flex;align-items:center;gap:8px;padding:10px 12px;margin:14px 0 6px;border-radius:13px;font-size:.8rem;color:var(--text-3); }
.agent-search svg{ width:15px;height:15px;flex:none; }
.agent-scroll{ flex:1 1 auto; min-height:0; min-width:0; overflow-y:auto; padding:4px 2px; }
.agent-sm{ display:block; font-size:.66rem; letter-spacing:.14em; text-transform:uppercase; color:var(--text-3); padding:10px 8px 4px; font-weight:600; }
.agent-item{ display:flex;align-items:center;gap:10px;padding:9px 11px;border-radius:12px;font-size:.82rem;color:var(--text-1);text-decoration:none;margin-bottom:2px;transition:.2s; }
.agent-item:hover{ background:rgba(var(--ink-rgba),.06); }
.agent-item.active{ background:rgba(var(--brand-purple),.14); box-shadow:inset 0 0 0 1px rgba(156,62,232,.4); }
.agent-item .ic{ width:27px;height:27px;border-radius:9px;display:grid;place-items:center;font-size:.72rem;flex:none;background:rgba(var(--ink-rgba),.07); }
.agent-item .tt{ flex:1; min-width:0; overflow:hidden; white-space:nowrap; text-overflow:ellipsis; font-weight:550; }
.agent-item .tt span{ display:block; font-size:.68rem; color:var(--text-3); font-weight:400; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.agent-item .time{ flex:none; margin-left:8px; font-size:.62rem; color:var(--text-3); }
.agent-item-wrap{ position:relative; }
.agent-item-wrap .agent-item{ transition:padding-right .15s; }
.agent-item-wrap:hover .agent-del{ opacity:1; }
.agent-item-wrap:hover .time,.agent-item-wrap:hover .agent-badge-warn{ opacity:0; }
.agent-item-title{ overflow:hidden;white-space:nowrap;text-overflow:ellipsis;font-size:.78rem;line-height:1.3; }
.agent-item-snippet{ display:block;font-size:.64rem;color:var(--text-3);overflow:hidden;white-space:nowrap;text-overflow:ellipsis;margin-top:2px; }
.agent-badge-warn{ flex:none;margin-left:8px;padding:2px 7px;border-radius:999px;font-size:.6rem;font-weight:600;color:var(--brand-gold);background:rgba(245,166,35,.14);border:1px solid rgba(245,166,35,.4);line-height:1.4;transition:.18s; }
.agent-del{ position:absolute; right:7px; top:50%; transform:translateY(-50%); width:26px;height:26px;border-radius:8px;display:grid;place-items:center;border:none;cursor:pointer;font-size:.8rem;color:var(--text-2);background:rgba(var(--ink-rgba),.06);opacity:0;transition:.18s;z-index:2; }
.agent-del:hover{ background:rgba(255,95,87,.18);color:#ff8a83; }
[data-theme="dark"] .agent-del{ color:#cdd; }
.agent-item-act{ position:absolute;right:6px;top:50%;transform:translateY(-50%);display:none;gap:2px;z-index:3;
  padding:2px;border-radius:9px;background:var(--glass-2);border:1px solid var(--glass-brd-soft);box-shadow:var(--shadow-1); }
.agent-item-wrap:hover .agent-item-act{ display:inline-flex; }
.agent-item-wrap:hover .time,.agent-item-wrap:hover .agent-badge-warn{ opacity:0; }
.agent-act-btn{ width:24px;height:24px;border:none;border-radius:7px;display:grid;place-items:center;font-size:.68rem;cursor:pointer;color:var(--text-2);background:transparent;transition:.15s; }
.agent-act-btn:hover{ background:rgba(156,62,232,.16);color:var(--brand-purple); }
.agent-act-btn.danger:hover{ background:rgba(255,95,87,.18);color:#ff8a83; }
.agent-item.pinned{ box-shadow:inset 0 0 0 1px rgba(245,166,35,.35); }
.agent-item.pinned .agent-item-title::after{ content:"⌖";margin-left:6px;color:var(--brand-gold);font-size:.6rem; }
.agent-title-row{ display:flex;align-items:center;gap:4px;min-width:0; }
.agent-rename-input{ width:100%;min-width:0;padding:4px 7px;border-radius:8px;font-size:.76rem;border:1px solid rgba(156,62,232,.5);background:var(--glass-2);color:var(--text-1);outline:none; }
/* search input */
.agent-search input{ flex:1;min-width:0;background:transparent;border:none;outline:none;color:var(--text-1);font-size:.8rem; }
.agent-search input::placeholder{ color:var(--text-3); }
.agent-search .cls{ border:none;background:transparent;color:var(--text-3);cursor:pointer;font-size:.8rem;display:none; }
.agent-search.has-q .cls{ display:grid; }
/* archived group */
.agent-arch{ }
.agent-arch summary{ display:flex;align-items:center;gap:6px;cursor:pointer;list-style:none;padding:10px 8px 4px;font-size:.66rem;letter-spacing:.14em;text-transform:uppercase;color:var(--text-3);font-weight:600; }
.agent-arch summary::-webkit-details-marker{ display:none; }
.agent-noresult{ padding:20px 8px;font-size:.78rem;color:var(--text-3);text-align:center;display:none; }
.agent-scroll.no-hit .agent-noresult{ display:block; }
.agent-filtered{ display:none !important; }
.agent-side-foot{ margin-top:auto;display:flex;align-items:center;gap:9px;padding:10px 12px;border-radius:13px;font-size:.76rem;color:var(--text-3); flex-shrink:0; min-width:0; background:var(--glass-1); -webkit-backdrop-filter:blur(20px) saturate(160%); backdrop-filter:blur(20px) saturate(160%); }
.agent-side-foot .dot{ width:8px;height:8px;border-radius:50%;background:var(--brand-green);box-shadow:0 0 0 4px rgba(2,171,85,.18); }

/* ---------- main / header ---------- */
.agent-main{ flex:1 1 auto; display:flex; flex-direction:column; min-width:0; min-height:0; overflow:hidden; }
.agent-header{ display:flex;align-items:center;justify-content:space-between;gap:14px;padding:13px 20px;border-bottom:1px solid var(--glass-brd-soft);-webkit-backdrop-filter:blur(18px) saturate(160%);backdrop-filter:blur(18px) saturate(160%); flex-shrink:0; min-width:0; }
.agent-header-left{ display:flex;align-items:center;gap:12px;min-width:0; }
.agent-header .tt b,.hc-title{ display:block;font-size:.95rem;font-weight:600; }
.agent-header .tt span,.hc-sub{ font-size:.72rem;color:var(--text-3);margin-top:2px; }
.agent-acts{ display:flex;gap:8px; }
.agent-iconbtn{ width:36px;height:36px;border-radius:11px;display:grid;place-items:center;background:rgba(var(--ink-rgba),.05);border:1px solid var(--glass-brd-soft);cursor:pointer;font-size:.86rem;color:var(--text-2);transition:.2s; }
.agent-iconbtn:hover{ background:rgba(var(--ink-rgba),.10); }
.agent-menu-btn{ display:none; }
.agent-resizer{ width:6px; margin-left:0; cursor:col-resize; flex:none; background:rgba(28,28,34,.06); transition:background .2s; }
[data-theme="dark"] .agent-resizer{ background:rgba(255,255,255,.05); }
.agent-resizer:hover{ background:rgba(156,62,232,.45); }
.agent-status{ display:flex;align-items:center;gap:6px;font-size:.66rem;padding:4px 11px;border-radius:99px;color:#0a7038;background:rgba(2,171,85,.14);border:1px solid rgba(2,171,85,.38); }
.agent-status .bdot,.agent-status i{ width:6px;height:6px;border-radius:50%;background:var(--brand-green);animation:agentblink 1.1s infinite; }
@keyframes agentblink{0%,100%{opacity:1}50%{opacity:.35}}
[data-theme="dark"] .agent-status{ color:#cdf1dd; background:rgba(2,171,85,.18); border-color:rgba(2,171,85,.5); }

/* ---------- chat area ---------- */
.agent-chat{ flex:1 1 auto; min-height:0; min-width:0; overflow-y:auto; display:flex; flex-direction:column; gap:14px; padding:22px 20px; }
.agent-msg{ display:flex; gap:10px; }
.agent-msg .av{ width:32px;height:32px;flex:none;border-radius:50%;display:grid;place-items:center;font-size:14px;color:#fff; }
.agent-msg.is-user{ justify-content:flex-end; }
.agent-msg.is-user .av{ order:2;background:linear-gradient(135deg,#b06dff,#7c2fd0);box-shadow:0 6px 16px -4px rgba(124,47,208,.7); }
.agent-msg.is-ai .av{ background:linear-gradient(135deg,#02AB55,#04703a);box-shadow:0 6px 16px -4px rgba(2,171,85,.7); }
.agent-msg .col{ display:flex;flex-direction:column;gap:8px;max-width:82%;min-width:0; }
.agent-bubble{ max-width:100%;padding:11px 15px;border-radius:18px;font-size:.9rem;line-height:1.62;overflow-wrap:break-word; }
.agent-msg.is-user .agent-bubble{ border:1px solid var(--user-brd);background:var(--user-bg);color:var(--text-1); }
.agent-msg.is-ai .agent-bubble{ border:1px solid var(--ai-brd);background:var(--ai-bg);color:var(--text-1); }
.agent-msg .t0{ border-top-left-radius:6px; } .agent-msg.is-user .t0{ border-top-right-radius:6px; }

/* markdown inside bubbles */
.markdown-content p,.markdown-reasoning p{ margin:.4em 0; }
.markdown-content pre,.markdown-reasoning pre{ background:rgba(0,0,0,.22);border:1px solid rgba(var(--ink-rgba),.10);border-radius:10px;padding:9px 11px;overflow-x:auto;font-size:.8rem; }
.markdown-content code,.markdown-reasoning code{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:rgba(var(--ink-rgba),.08);border-radius:5px;padding:.1em .35em;font-size:.84em; }
.markdown-content pre code,.markdown-reasoning pre code{ background:none;padding:0; }
.markdown-content a{ color:var(--brand-blue); }

/* reasoning collapsible */
.agent-reason{ margin-bottom:8px; }
.agent-reason summary{ list-style:none; display:flex;align-items:center;gap:8px;font-size:.74rem;color:var(--text-2);padding:8px 12px;border-radius:12px;cursor:pointer;background:rgba(var(--ink-rgba),.05);border:1px solid var(--glass-brd-soft);user-select:none; }
.agent-reason summary::-webkit-details-marker{ display:none; }
.agent-reason[open] summary{ color:var(--brand-purple); }
.agent-reason summary .arr{ font-size:.6rem;transition:.3s;color:var(--text-3); }
.agent-reason[open] summary .arr{ transform:rotate(90deg); }
.agent-reason-body{ color:var(--text-2);font-size:.82rem;padding:10px 12px;border-left:2px solid rgba(156,62,232,.5);margin:6px 0 0 6px; }

/* typing */
.agent-typing{ display:inline-flex;gap:5px;align-items:center;padding:16px; }
.agent-typing>*{ width:7px;height:7px;border-radius:50%;background:var(--brand-green);display:block;animation:agentbounce 1.3s infinite; }
.agent-typing>*:nth-child(2){ animation-delay:.18s;} .agent-typing>*:nth-child(3){ animation-delay:.36s;}
@keyframes agentbounce{0%,60%,100%{transform:translateY(0);opacity:.5}30%{transform:translateY(-4px);opacity:1}}

/* streaming status bar：贯穿整个生成过程，让用户明确知道模型仍在工作
   注意：这里必须用独立的 .agent-stream-status，不能复用 .agent-status
   （后者是 header 右上角那枚绿色「就绪」徽章，类名撞车会被这里覆盖） */
.agent-stream-status{ display:flex;align-items:center;gap:8px;margin:8px 4px 2px;padding:0;font-size:.74rem;color:var(--text-3); }
.agent-stream-status .dot{ width:8px;height:8px;border-radius:50%;background:var(--brand-gold);box-shadow:0 0 8px var(--brand-gold);animation:agentstatusPulse 1.1s ease-in-out infinite; flex:none; }
@keyframes agentstatusPulse{0%,100%{opacity:.35;transform:scale(.85)}50%{opacity:1;transform:scale(1.15)}}
.agent-caret{ display:inline-block;width:2px;height:1em;margin-left:2px;vertical-align:-.15em;background:var(--brand-green);animation:agentcaret 1s steps(1) infinite; }
@keyframes agentcaret{0%,49%{opacity:1}50%,100%{opacity:0}}
.agent-meta{ display:flex;align-items:center;gap:8px;font-size:.68rem;color:var(--text-3); }
.agent-meta .pill{ padding:3px 10px;border-radius:99px;background:rgba(var(--ink-rgba),.05);border:1px solid var(--glass-brd-soft); }

/* composer */
.agent-composer{ display:flex;align-items:flex-end;gap:10px;padding:10px 12px 16px;margin:0 20px 14px;border-radius:20px; flex-shrink:0; -webkit-backdrop-filter:blur(20px) saturate(160%); backdrop-filter:blur(20px) saturate(160%); }
.agent-input-wrap{ flex:1; min-width:0; position:relative; display:flex; align-items:center; }
.agent-input{ flex:1; width:100%;background:transparent;border:none;outline:none;resize:none;font-size:.9rem;line-height:1.5;color:var(--text-1);min-height:44px;max-height:150px;overflow-y:auto;font-family:inherit; }
.agent-input:empty::before{ content:attr(data-ph); color:var(--text-3); pointer-events:none; }
.agent-input:focus{ outline:none; }
.agent-composer .ph{ position:absolute;pointer-events:none;color:var(--text-3);font-size:.9rem; }
.agent-send{ width:38px;height:38px;flex:none;border:none;border-radius:13px;display:grid;place-items:center;color:#fff;cursor:pointer;
  background:linear-gradient(135deg,#9C3EE8,#02AB55);box-shadow:0 10px 20px -7px rgba(156,62,232,.7); }
.agent-send:hover{ filter:brightness(1.08); }
.agent-send svg{ width:16px;height:16px; }
/* 语音输入：与发送按钮同尺寸，点击后红色脉冲表示正在听 */
.agent-mic{ width:38px;height:38px;flex:none;border-radius:13px;display:grid;place-items:center;cursor:pointer;font-size:1rem;
  color:var(--text-2);background:rgba(var(--ink-rgba),.06);border:1px solid var(--glass-brd-soft);transition:.18s; }
.agent-mic:hover{ background:rgba(var(--ink-rgba),.11); color:var(--brand-purple); }
.agent-mic:disabled{ opacity:.45;cursor:not-allowed; }
.agent-mic.is-listening{ color:#fff;border-color:transparent;
  background:linear-gradient(135deg,#ff5f57,#d92d20);animation:agentmicpulse 1.2s ease-out infinite; }
@keyframes agentmicpulse{ 0%{box-shadow:0 0 0 0 rgba(255,95,87,.55)} 70%{box-shadow:0 0 0 10px rgba(255,95,87,0)} 100%{box-shadow:0 0 0 0 rgba(255,95,87,0)} }
/* 发送中：禁用态 + 轻微旋转，避免面试演示时连点造成重复提问 */
.agent-send:disabled{ opacity:.72;cursor:wait; }
.agent-send.is-sending svg{ animation:agentsendspin 1s linear infinite; }
@keyframes agentsendspin{ to{ transform:rotate(360deg); } }

/* stream controls */
.agent-ctl{ margin-top:8px;display:inline-flex;align-items:center;gap:8px;flex-wrap:wrap; }
.agent-btn{ padding:8px 15px;border-radius:12px;font-size:.8rem;font-weight:550;cursor:pointer;border:none;transition:.2s; }
.agent-btn.stop{ background:rgba(255,95,87,.16);color:#ff8a83;border:1px solid rgba(255,95,87,.45); }
.agent-btn.resume{ background:linear-gradient(135deg,#9C3EE8,#02AB55);color:#fff;box-shadow:0 10px 20px -8px rgba(156,62,232,.6); }
.agent-btn:disabled{ opacity:.5;cursor:default; }
.agent-btn:hover:not(:disabled){ transform:translateY(-1px); }

/* HITL approval */
.agent-mask{ position:fixed;inset:0;z-index:50;display:grid;place-items:center;background:rgba(5,5,12,.36);-webkit-backdrop-filter:blur(8px);backdrop-filter:blur(8px);animation:agentfade .3s ease-out; }
.agent-approval{ width:min(460px,88%);padding:22px;border-radius:24px;animation:agentpop .4s cubic-bezier(.2,.9,.25,1.15); }
@keyframes agentpop{ from{opacity:0;transform:scale(.94) translateY(10px)}to{opacity:1;transform:none} }
@keyframes agentfade{ from{opacity:0}to{opacity:1} }
.agent-approval .ahead{ display:flex;align-items:center;gap:12px; }
.agent-shield{ width:46px;height:46px;flex:none;border-radius:14px;display:grid;place-items:center;font-size:22px;background:rgba(245,166,35,.16);border:1px solid rgba(245,166,35,.42);box-shadow:0 10px 24px -8px rgba(245,166,35,.5); }
.agent-approval .ahead b{ font-size:1rem; }
.agent-approval .ahead span{ display:block;font-size:.72rem;color:var(--brand-gold);font-weight:400; }
.agent-approval .why{ font-size:.8rem;color:var(--text-2);line-height:1.5;margin-top:13px; }
.agent-approval .argbox{ margin-top:12px;padding:10px 12px;border-radius:13px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.7rem;color:#ffd9a0;background:rgba(245,166,35,.08);border:1px solid rgba(245,166,35,.3); }
.agent-approval .btnrow{ display:flex;gap:10px;margin-top:18px; }
/* reduced motion */
@media (prefers-reduced-motion: reduce){
  *{ animation-duration:.01ms !important; transition-duration:.1s !important; }
  .agent-caret{ animation:none; }
}
@media (max-width:720px){
  #sidebar{ position:absolute;left:0;top:0;bottom:0;z-index:20;width:82vw;max-width:320px;box-shadow:var(--shadow-2);transform:translateX(-110%);transition:transform .3s; }
  #sidebar.open{ transform:none; }
  .agent-menu-btn{ display:grid; }
}
/* utilities replacing removed Tailwind/DaisyUI CDN */
.block{ display:block; }
.hidden{ display:none !important; }
@keyframes fadeIn{ from{opacity:0;transform:translateY(10px)} to{opacity:1;transform:none} }
.animate-fadeIn{ animation:fadeIn .3s ease-out forwards; }
.agent-error{ padding:14px 16px;border-radius:16px;color:var(--brand-red);background:rgba(255,95,87,.10);border:1px solid rgba(255,95,87,.30);font-size:.82rem;line-height:1.5; }
/* 错误技术细节折叠（默认收起，避免吓到普通用户；排查时可展开） */
.agent-err-detail{ margin-top:8px;font-size:.72rem;color:var(--text-3); }
.agent-err-detail summary{ cursor:pointer;opacity:.85; }
.agent-err-detail code{ display:block;margin-top:6px;padding:8px 10px;border-radius:10px;background:rgba(0,0,0,.22);white-space:pre-wrap;word-break:break-all;font-size:.7rem;color:var(--text-2); }
/* 工具 / RAG 证据展开（溯源） */
.agent-tool-detail{ margin-top:6px; }
.agent-tool-detail summary{ cursor:pointer;font-size:.72rem;color:var(--text-3); }
.agent-tool-detail pre{ margin-top:6px;padding:8px 10px;border-radius:10px;background:rgba(0,0,0,.22);white-space:pre-wrap;word-break:break-word;font-size:.7rem;color:var(--text-2);max-height:240px;overflow:auto; }
.agent-run-meta{ margin-top:6px;opacity:.75;font-size:.72rem; }
/* streaming tool cards (P2.2) */
.agent-tools{ display:flex;flex-direction:column;gap:8px;margin-top:10px; }
.agent-tool-chip{ display:flex;align-items:flex-start;gap:9px;padding:9px 12px;border-radius:12px;font-size:.74rem;color:var(--text-2);
  background:var(--glass-2);border:1px solid var(--glass-brd-soft);box-shadow:var(--shadow-1);max-width:560px;animation:agentpop .25s cubic-bezier(.2,.9,.25,1.15); }
.agent-tool-chip .tool-dot{ width:8px;height:8px;flex:none;margin-top:5px;border-radius:50%;background:var(--brand-green);box-shadow:0 0 0 4px rgba(2,171,85,.18); }
.agent-tool-chip b{ font-weight:600;color:var(--text-1);font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.72rem; }
.agent-tool-chip p{ margin:3px 0 0;font-size:.7rem;line-height:1.5;color:var(--text-3);word-break:break-all; }
/* assistant message hover actions (copy / regenerate) */
.agent-msg-ctl{ display:none;align-items:center;gap:6px;margin-top:8px; }
.agent-msg.is-ai:hover .agent-msg-ctl,.agent-msg-ctl.show{ display:inline-flex; }
.agent-mini-btn{ padding:4px 10px;border-radius:9px;border:1px solid var(--glass-brd-soft);background:var(--glass-2);color:var(--text-2);font-size:.7rem;cursor:pointer;transition:.18s; }
.agent-mini-btn:hover{ color:var(--text-1);box-shadow:var(--shadow-1); }
/* 主行动按钮：在卡片的一堆次要按钮里突出「一键执行」入口 */
.agent-mini-btn-primary{ color:#fff;border-color:transparent;background:linear-gradient(135deg,#9C3EE8,#02AB55);box-shadow:0 8px 18px -8px rgba(156,62,232,.75); }
.agent-mini-btn-primary:hover{ color:#fff;filter:brightness(1.08); }
/* 全流程导航：让"下一步"始终可见，不必回侧栏找入口 */
.flow-bar{ display:flex;align-items:center;gap:14px;padding:9px 14px;margin:0 0 14px;border-radius:14px;flex-wrap:wrap; }
.flow-hd{ font-size:.72rem;color:var(--text-3);white-space:nowrap; }
.flow-steps{ display:flex;align-items:center;gap:6px;flex-wrap:wrap; }
.flow-step{ padding:5px 11px;border-radius:9px;font-size:.72rem;color:var(--text-2);text-decoration:none;
  border:1px solid var(--glass-brd-soft);background:rgba(var(--ink-rgba),.04);transition:.18s; }
.flow-step:hover{ background:rgba(var(--ink-rgba),.10);color:var(--text-1); }
.flow-step.is-active{ color:#fff;border-color:transparent;font-weight:600;
  background:linear-gradient(135deg,#9C3EE8,#02AB55);box-shadow:0 8px 18px -8px rgba(156,62,232,.7); }
/* per-message token/cost footnote */
.agent-meta{ font-size:.62rem;color:var(--text-3);margin-top:6px;opacity:.8; }
/* system note (busy / rate-limited) */
.agent-sys-note{ align-self:center;margin:8px auto;max-width:460px;padding:9px 14px;border-radius:12px;font-size:.74rem;color:var(--text-2);background:var(--glass-2);border:1px solid var(--glass-brd-soft);box-shadow:var(--shadow-1);text-align:center; }
/* global toast */
.agent-toast{ position:fixed;left:50%;top:20px;transform:translateX(-50%) translateY(-14px);z-index:120;padding:10px 18px;border-radius:14px;font-size:.8rem;font-weight:550;color:var(--text-1);background:var(--glass-2);border:1px solid var(--glass-brd-soft);box-shadow:var(--shadow-2);opacity:0;transition:.25s;pointer-events:none; }
.agent-toast.show{ opacity:1;transform:translateX(-50%) translateY(0); }
.agent-toast.err{ color:var(--brand-red);border-color:rgba(255,95,87,.4); }
/* empty-state hero */
.agent-hero{ margin:auto;max-width:560px;text-align:center;padding:24px 16px; }
.agent-hero .agent-orb.hero{ width:64px;height:64px;font-size:30px;margin:0 auto 18px; }
.agent-hero-title{ font-size:1.45rem;font-weight:650;margin-bottom:10px; }
.agent-hero-sub{ font-size:.86rem;color:var(--text-2);line-height:1.6;margin-bottom:26px; }
.agent-sugg-grid{ display:grid;grid-template-columns:repeat(2,1fr);gap:12px; }
.agent-sugg-card{ text-align:left;padding:16px;border-radius:18px;cursor:pointer;color:var(--text-1);transition:.2s; }
.agent-sugg-card:hover{ transform:translateY(-2px);box-shadow:var(--shadow-2); }
.agent-sugg-head{ margin-bottom:10px; }
.agent-sugg-ic,.sug-ic{ font-size:1.25rem; }
.agent-sugg-txt{ font-size:.88rem;font-weight:550;line-height:1.4; }
.agent-sugg-tag{ font-size:.68rem;color:var(--text-2);margin-top:8px; }
@media (max-width:520px){ .agent-sugg-grid{ grid-template-columns:1fr; } }
/* 演示流水线：把「上传简历→解析JD→匹配→面试→报告」变成可点步骤 */
.agent-demo{ margin:0 auto 22px;padding:14px 16px;border-radius:18px;text-align:left; }
.agent-demo-hd{ display:flex;align-items:center;gap:8px;font-size:.72rem;color:var(--text-2);margin-bottom:12px;letter-spacing:.04em; }
.agent-demo-hd b{ color:var(--text-1);font-weight:600; }
.agent-demo-steps{ display:flex;gap:8px;flex-wrap:wrap; }
.agent-demo-step{
  display:flex;align-items:center;gap:6px;padding:7px 11px;border-radius:11px;
  border:1px solid var(--glass-brd-soft);background:rgba(var(--ink-rgba),.04);
  color:var(--text-2);font-size:.74rem;cursor:pointer;transition:.18s;
}
.agent-demo-step:hover{ background:rgba(var(--ink-rgba),.10);color:var(--text-1);transform:translateY(-1px); }
.agent-demo-step .n{
  display:grid;place-items:center;width:17px;height:17px;border-radius:50%;
  background:var(--brand,#7c5cff);color:#fff;font-size:.62rem;font-weight:700;flex:none;
}
.agent-demo-note{ font-size:.68rem;color:var(--text-2);margin-top:10px;line-height:1.5; }
@media (max-width:520px){ .agent-demo-steps{ display:grid;grid-template-columns:1fr 1fr; } }

/* ===========================================================
   不支持 backdrop-filter 的环境（嵌入式预览 / WebView）降级：
   关闭背景模糊、改用较不透明的实色玻璃，避免
   半透明边框闪烁、元素重叠、文字与深色背景糊在一起。
   =========================================================== */
@supports not ((backdrop-filter: blur(1px)) or (-webkit-backdrop-filter: blur(1px))){
  .glass,.glass-soft,.agent-sidebar,.agent-header,.agent-composer,.agent-mask,.agent-approval,#sidebar,.agent-item-act,.agent-search{
    -webkit-backdrop-filter:none !important; backdrop-filter:none !important; }
  .agent-sidebar{ background:linear-gradient(150deg,#e9ecf4,#f4f6fb); }
  .glass,.glass-soft,.agent-composer{ background:linear-gradient(150deg,#f4f5fa,#eceef6); }
  .agent-header{ background:rgba(244,245,250,.96); }
  [data-theme="dark"] .agent-sidebar{ background:linear-gradient(150deg,#16161f,#13131b); }
  [data-theme="dark"] .glass,[data-theme="dark"] .glass-soft,[data-theme="dark"] .agent-composer{ background:linear-gradient(150deg,#1c1c27,#191922); }
  [data-theme="dark"] .agent-header{ background:rgba(19,19,27,.97); }
  .agent-bubble{ box-shadow:none; }
  .agent-item.active{ box-shadow:none; }
}

/* ===========================================================
   业务页面（简历/职位/知识库/面试/看板/登录）共用样式
   —— 全部复用上方玻璃拟态 token，不引入新框架
   =========================================================== */
.biz-scroll{ flex:1 1 auto; min-height:0; overflow-y:auto; padding:22px 24px; display:flex; flex-direction:column; gap:16px; }
.biz-grid{ display:grid; grid-template-columns:repeat(auto-fill,minmax(280px,1fr)); gap:14px; }
.biz-card{ padding:16px 18px; border-radius:18px; display:flex; flex-direction:column; gap:10px; }
.biz-card-head{ display:flex; align-items:center; gap:10px; min-width:0; }
.biz-card-title{ font-size:.88rem; font-weight:600; overflow:hidden; white-space:nowrap; text-overflow:ellipsis; min-width:0; flex:1; }
.biz-meta{ font-size:.68rem; color:var(--text-3); }
.biz-actions{ display:flex; gap:8px; flex-wrap:wrap; margin-top:auto; padding-top:6px; }
.biz-empty{ padding:48px 16px; text-align:center; color:var(--text-3); font-size:.84rem; }
.biz-note{ font-size:.72rem; color:var(--text-3); line-height:1.5; }
.biz-row{ display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
/* 表单 */
.biz-form{ display:flex; flex-direction:column; gap:12px; }
.biz-field{ display:flex; flex-direction:column; gap:6px; font-size:.76rem; color:var(--text-1); font-weight:600; }
.biz-input,.biz-textarea,.biz-select{ width:100%; padding:10px 12px; border-radius:12px; border:1px solid var(--glass-brd-soft); background:var(--glass-2); color:var(--text-1); font-size:.84rem; outline:none; font-family:inherit; }
.biz-input:focus,.biz-textarea:focus,.biz-select:focus{ border-color:rgba(156,62,232,.5); }
.biz-textarea{ min-height:150px; resize:vertical; line-height:1.55; }
.biz-submit{ align-self:flex-start; padding:10px 18px; border:none; border-radius:13px; font-size:.82rem; font-weight:600; color:#fff; cursor:pointer; background:linear-gradient(135deg,#9C3EE8,#02AB55); box-shadow:0 12px 24px -8px rgba(156,62,232,.7); }
.biz-submit:hover{ filter:brightness(1.08); }
.biz-submit:disabled{ opacity:.7;cursor:wait;filter:saturate(.7); }
/* 徽标 */
.badge{ display:inline-block; flex:none; padding:2px 9px; border-radius:999px; font-size:.64rem; font-weight:600; border:1px solid transparent; line-height:1.5; }
.badge.resume{ color:#7c2fd0; background:rgba(156,62,232,.12); border-color:rgba(156,62,232,.35); }
.badge.jd{ color:#0a7038; background:rgba(2,171,85,.12); border-color:rgba(2,171,85,.35); }
.badge.knowledge{ color:#1b6ec2; background:rgba(58,160,255,.12); border-color:rgba(58,160,255,.35); }
.badge.warn{ color:var(--brand-gold); background:rgba(245,166,35,.14); border-color:rgba(245,166,35,.4); }
.badge.ok{ color:#0a7038; background:rgba(2,171,85,.14); border-color:rgba(2,171,85,.4); }
.badge.err{ color:#ff8a83; background:rgba(255,95,87,.14); border-color:rgba(255,95,87,.4); }
[data-theme="dark"] .badge.resume{ color:#d9b8ff; }
[data-theme="dark"] .badge.jd,[data-theme="dark"] .badge.ok{ color:#cdf1dd; }
[data-theme="dark"] .badge.knowledge{ color:#bfe0ff; }
/* 表格 */
.biz-table{ width:100%; border-collapse:collapse; font-size:.78rem; }
.biz-table th{ text-align:left; font-weight:600; color:var(--text-3); font-size:.68rem; letter-spacing:.06em; padding:8px 10px; border-bottom:1px solid var(--glass-brd-soft); white-space:nowrap; }
.biz-table td{ padding:9px 10px; border-bottom:1px solid rgba(var(--ink-rgba),.06); color:var(--text-1); }
.biz-table tr:hover td{ background:rgba(var(--ink-rgba),.03); }
.biz-table .mono{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:.72rem; }
/* 统计卡 */
.stat-num{ font-size:1.5rem; font-weight:650; letter-spacing:-.02em; }
.stat-label{ font-size:.7rem; color:var(--text-3); }
/* 页面提示条（?msg= 回显） */
.biz-banner{ padding:10px 14px; border-radius:13px; font-size:.78rem; color:var(--text-2); background:var(--glass-2); border:1px solid var(--glass-brd-soft); box-shadow:var(--shadow-1); }
.biz-banner.err{ color:var(--brand-red); border-color:rgba(255,95,87,.4); background:rgba(255,95,87,.08); }
/* 登录/注册卡片 */
.login-center{ flex:1 1 auto; min-height:0; display:grid; place-items:center; padding:24px; overflow-y:auto; }
.login-card{ width:min(400px,92vw); padding:30px 28px; border-radius:24px; display:flex; flex-direction:column; gap:16px; animation:agentpop .4s cubic-bezier(.2,.9,.25,1.15); }
.login-card .agent-orb.hero{ width:52px; height:52px; font-size:24px; margin:0 auto; }
.login-title{ font-size:1.15rem; font-weight:650; text-align:center; }
.login-sub{ font-size:.76rem; color:var(--text-3); text-align:center; margin-top:6px; }
.login-err{ padding:10px 12px; border-radius:12px; font-size:.78rem; color:var(--brand-red); background:rgba(255,95,87,.10); border:1px solid rgba(255,95,87,.3); }
.login-foot{ display:flex; justify-content:space-between; align-items:center; gap:12px; font-size:.76rem; color:var(--text-2); margin-top:4px; }
.login-foot a,.login-foot button{ font-size:.76rem;text-decoration:none;background:none;border:none;padding:6px 0;cursor:pointer;font-family:inherit; }
.login-foot a:hover,.login-foot button:hover{ text-decoration:underline;filter:brightness(1.15); }
.login-link-primary{ color:var(--brand-purple)!important;font-weight:600; }
.login-link-ghost{ color:var(--text-1)!important; }
.login-btn{ padding:11px; border:none; border-radius:13px; font-size:.88rem; font-weight:600; color:#fff; cursor:pointer; background:linear-gradient(135deg,#9C3EE8,#02AB55); box-shadow:0 12px 24px -8px rgba(156,62,232,.7); }
.login-btn:hover{ filter:brightness(1.08); }
/* 侧栏工作区导航 + 登录态底栏 */
.agent-nav{ flex:none; display:flex; flex-direction:column; gap:2px; padding-bottom:4px; }
.agent-nav .agent-item .tt{ font-weight:500; }
.agent-logout{ margin-left:auto; flex:none; font-size:.7rem; color:var(--text-2); text-decoration:none; padding:4px 10px; border-radius:9px; border:1px solid var(--glass-brd-soft); background:rgba(var(--ink-rgba),.05); }
.agent-logout:hover{ color:var(--brand-red); border-color:rgba(255,95,87,.4); }
.agent-side-foot .tt{ flex:1; min-width:0; overflow:hidden; white-space:nowrap; text-overflow:ellipsis; color:var(--text-2); }
"""
theme_init = Script('(function(){try{var t=localStorage.getItem("agent-theme");if(t)document.documentElement.dataset.theme=t;}catch(e){}})();')
confirm_script = Script('''
(function(){
  if (window.agentConfirm) return;
  window.agentConfirm = function(msg, onOk, title){
    var mask = document.createElement('div');
    mask.className = 'agent-mask';
    mask.style.zIndex = '80';
    var html =
      '<div class="agent-approval glass" style="width:min(400px,90%)">' +
        '<div class="ahead"><div class="agent-shield">🗑</div>' +
          '<div><b class="ac-title">删除会话？</b><span>此操作不可撤销</span></div></div>' +
        '<div class="why"></div>' +
        '<div class="btnrow">' +
          '<button type="button" class="agent-btn stop" data-a="cancel">取消</button>' +
          '<button type="button" class="agent-btn resume" data-a="ok">确认删除</button>' +
        '</div></div>';
    mask.innerHTML = html;
    var q = mask.querySelector('.why');
    if (msg && q) q.textContent = msg;
    if (title) mask.querySelector('.ac-title').textContent = title;
    document.body.appendChild(mask);
    function close(){ if (mask && mask.parentNode) mask.parentNode.removeChild(mask); }
    mask.querySelector('[data-a="cancel"]').addEventListener('click', close);
    mask.querySelector('[data-a="ok"]').addEventListener('click', function(){ close(); if (onOk) onOk(); });
    mask.addEventListener('click', function(e){ if (e.target === mask) close(); });
  };
})();
''')
actions_script = Script('''
(function(){
  if (window.agentToast) return;
  var toastTimer = null;
  window.agentToast = function(msg, isErr){
    var el = document.querySelector('.agent-toast');
    if (!el) {
      el = document.createElement('div');
      el.className = 'agent-toast';
      document.body.appendChild(el);
    }
    el.textContent = msg;
    el.classList.toggle('err', !!isErr);
    el.classList.add('show');
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(function(){ el.classList.remove('show'); }, 2200);
  };
  window.agentCopyText = function(text){
    var done = function(){ window.agentToast('已复制'); };
    var fail = function(){ window.agentToast('复制失败', true); };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text || '').then(done, fail);
    } else {
      try {
        var ta = document.createElement('textarea');
        ta.value = text || '';
        ta.style.position = 'fixed'; ta.style.opacity = '0';
        document.body.appendChild(ta); ta.select();
        document.execCommand('copy'); document.body.removeChild(ta);
        done();
      } catch (_) { fail(); }
    }
  };
  window.agentRegenerate = function(threadId, text){
    var bubble = document.getElementById('msg-input-div');
    var hid = document.getElementById('msg-input');
    if (bubble) { bubble.innerText = text; }
    if (hid) { hid.value = text; }
    var form = document.querySelector('#chat-input-bubble form');
    if (!form) return window.agentToast('无法重新生成', true);
    htmx.trigger(form, 'submit');
  };
  window.agentRegenerateByBtn = function(btn){
    var tid = btn.getAttribute('data-thread');
    var txt = btn.getAttribute('data-regen') || '';
    window.agentRegenerate(tid, txt);
  };
  // 回答质量反馈（👍/👎）落库，用于后续调优
  window.agentFeedback = function(btn){
    var tid = btn.getAttribute('data-thread');
    var rating = btn.getAttribute('data-fb');
    var idx = btn.getAttribute('data-idx') || '';
    if (!tid || !rating) return;
    fetch('/conversations/' + tid + '/feedback', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({idx: idx, rating: rating})
    }).then(function(r){
      window.agentToast(r.ok ? '已记录反馈，谢谢！' : '反馈失败', !r.ok);
    }).catch(function(){ window.agentToast('反馈失败', true); });
  };
  // 主题切换：全局唯一实现，聊天页 / 业务页共用；同步 dataset + localStorage
  window.agentToggleTheme = function(){
    var root = document.documentElement;
    var next = (root.dataset.theme === 'dark') ? 'light' : 'dark';
    root.dataset.theme = next;
    try { localStorage.setItem('agent-theme', next); } catch (e) {}
    window.agentToast(next === 'dark' ? '已切换到深色' : '已切换到浅色');
  };
})();
''')
sidebar_script = Script('''
(function(){
  if (window.agentRenameThread) return;

  window.agentToggleMeta = function(id, field, value){
    fetch('/conversations/' + id + '/meta', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ [field]: (value === 'true' || value === true) })
    }).then(function(r){ if (r.ok) location.reload(); else window.agentToast('操作失败', true); })
    .catch(function(){ window.agentToast('操作失败', true); });
  };

  window.agentRenameThread = function(id){
    var wrap = document.querySelector('.agent-item-wrap[data-thread="' + id + '"]');
    if (!wrap) return;
    var row = wrap.querySelector('.agent-title-row');
    var old = wrap.querySelector('.agent-item-title');
    if (!row || !old) return;
    var txt = old.textContent || '';
    row.replaceChildren();
    var inp = document.createElement('input');
    inp.className = 'agent-rename-input';
    inp.value = txt;
    inp.maxLength = 60;
    row.appendChild(inp);
    inp.focus(); inp.select();
    var restore = function(){ row.replaceChildren(old); };
    var commit = function(save){
      var v = inp.value.trim();
      if (save && v && v !== txt) {
        fetch('/conversations/' + id + '/meta', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ title: v })
        }).then(function(r){
          if (r.ok) { old.textContent = v; restore(); }
          else { window.agentToast('重命名失败', true); restore(); }
        }).catch(function(){ window.agentToast('重命名失败', true); restore(); });
      } else { restore(); }
    };
    inp.addEventListener('keydown', function(e){
      if (e.key === 'Enter') { e.preventDefault(); commit(true); }
      else if (e.key === 'Escape') { commit(false); }
    });
    inp.addEventListener('blur', function(){ commit(true); });
  };

  window.filterSearch = function(q){
    q = (q || '').trim().toLowerCase();
    var scroll = document.querySelector('.agent-scroll');
    var items = scroll ? scroll.querySelectorAll('.agent-item-wrap') : [];
    var hits = 0;
    for (var i = 0; i < items.length; i++) {
      var hay = (items[i].getAttribute('data-search') || '').toLowerCase();
      var match = !q || hay.indexOf(q) > -1;
      items[i].classList.toggle('agent-filtered', !match);
      if (match) hits++;
    }
    var box = document.getElementById('sidebar-search');
    var boxEl = box ? box.closest('.agent-search') : null;
    if (boxEl) boxEl.classList.toggle('has-q', !!q);
    if (scroll) scroll.classList.toggle('no-hit', !!q && hits === 0);
  };

  window.clearSearch = function(){
    var box = document.getElementById('sidebar-search');
    if (box) box.value = '';
    filterSearch('');
  };

  var init = function(){
    var box = document.getElementById('sidebar-search');
    if (box) {
      box.addEventListener('input', function(){ filterSearch(box.value); });
    }
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
''')
prefill_script = Script('''
(function(){
  function tryPrefill(attempts){
    var div = document.getElementById('msg-input-div');
    var hid = document.getElementById('msg-input');
    if (!div || !hid) {
      if (attempts < 10) setTimeout(function(){ tryPrefill(attempts + 1); }, 120);
      return;
    }
    var q = new URLSearchParams(location.search);
    // 链式指令：本条发出后，等响应成功再自动发下一条（出题 → 面试）
    var chain = q.get('chain');
    try {
      if (chain) sessionStorage.setItem('agent_chain_next', chain);
      else sessionStorage.removeItem('agent_chain_next');  // 新页面清掉旧队列，防误发
    } catch (_) {}
    var pre = q.get('prefill');
    if (!pre) return;
    var auto = q.get('autosend') === '1';
    div.innerText = pre;
    hid.value = pre;
    div.focus();
    // 清掉 query，防止刷新页面重复发送
    history.replaceState(null, '', location.pathname);
    if (auto) {
      // 等 htmx / composer 钩子绑定完成后再点，避免走原生表单提交导致整页跳转
      setTimeout(function(){
        var btn = document.getElementById('send-button');
        if (btn && !btn.disabled) btn.click();
      }, 300);
    }
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', function(){ tryPrefill(0); });
  else setTimeout(function(){ tryPrefill(0); }, 0);
})();
''')
# 前端全局异常边界：未捕获错误/未处理的 Promise 拒绝时给出友好提示，避免“白屏无反应”
error_boundary_script = Script('''
(function(){
  if (window.__agentErrBound) return; window.__agentErrBound = true;
  var shown = false;
  function report(kind, detail){
    try { console.error('[agent]', kind, detail); } catch(_){}
    if (shown) return; shown = true;
    try { if (window.agentToast) window.agentToast('页面出现异常，请刷新重试', true); } catch(_){}
    setTimeout(function(){ shown = false; }, 4000);
  }
  window.addEventListener('error', function(ev){ if (ev && ev.message) report('error', ev.message); });
  window.addEventListener('unhandledrejection', function(ev){ report('unhandledrejection', ev && ev.reason); });
})();
''')
# 输入框统一处理：请求前注入消息内容、成功后清空、自增高。
# 用 htmx 事件钩子而不是 hx-on--* 属性，避免“JS 直接触发提交”时时序不稳导致消息发不出去。
composer_script = Script('''
(function(){
  if (window.__agentComposerBound) return; window.__agentComposerBound = true;

  // 请求期间禁用发送按钮：避免连点造成重复提问，同时给用户明确的"正在处理"反馈
  document.addEventListener('htmx:beforeRequest', function(evt){
    var form = (evt.detail && evt.detail.elt) || evt.target;
    if (!form || !form.querySelector || !form.querySelector('#msg-input-div')) return;
    var btn = document.getElementById('send-button');
    if (btn) { btn.disabled = true; btn.classList.add('is-sending'); btn.title = '发送中…'; }
  });
  document.addEventListener('htmx:afterRequest', function(evt){
    var form = (evt.detail && evt.detail.elt) || evt.target;
    if (!form || !form.querySelector || !form.querySelector('#msg-input-div')) return;
    var btn = document.getElementById('send-button');
    if (btn) { btn.disabled = false; btn.classList.remove('is-sending'); btn.title = '发送'; }
  });

  // 请求发出前：把 contenteditable 的内容注入到请求参数（快捷键/回车/点发送都走这里）
  document.addEventListener('htmx:configRequest', function(evt){
    var form = (evt.detail && evt.detail.elt) || evt.target;
    if (!form || !form.querySelector) return;
    var div = form.querySelector('#msg-input-div');
    if (!div) return;
    var hid = form.querySelector('#msg-input');
    var text = (div.innerText || '').trim();
    if (!text && hid && hid.value) text = hid.value;   // 兜底：用已同步的隐藏域
    if (evt.detail && evt.detail.parameters) evt.detail.parameters['msg'] = text;
    if (hid) hid.value = text;
  });

  // 请求返回后：只有“消息已受理”（响应带专用标记）才清空输入框，否则保留用户输入
  document.addEventListener('htmx:afterRequest', function(evt){
    var form = (evt.detail && evt.detail.elt) || evt.target;
    if (!form || !form.querySelector) return;
    var div = form.querySelector('#msg-input-div');
    if (!div) return;
    var xhr = evt.detail && evt.detail.xhr;
    var ok = evt.detail && evt.detail.successful && xhr && xhr.responseText &&
             xhr.responseText.indexOf('data-agent-accepted') !== -1;
    if (ok) {
      div.innerHTML = '';
      var hid = form.querySelector('#msg-input');
      if (hid) hid.value = '';
    }
  });

  // 输入框自增高（替代原本依赖 hx-on--load 的实现）
  document.addEventListener('input', function(e){
    var t = e.target;
    if (t && t.id === 'msg-input-div') {
      t.style.height = 'auto';
      t.style.height = (t.scrollHeight > 44 ? Math.min(t.scrollHeight, 150) : 44) + 'px';
    }
  }, true);
})();
''')
# 语音输入：用浏览器原生 Web Speech API，无需引入任何依赖。
# 走事件委托绑定，会话切换 / htmx 局部刷新后按钮依然可用。
voice_script = Script(r'''
(function(){
  if (window.__agentVoiceBound) return; window.__agentVoiceBound = true;
  var SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  var rec = null, listening = false, baseText = '';

  function inputEl(){ return document.getElementById('msg-input-div'); }
  function micBtn(){ return document.getElementById('mic-button'); }
  function toast(msg, isErr){ if (window.agentToast) window.agentToast(msg, isErr); }

  function setListening(on){
    listening = on;
    var b = micBtn();
    if (b) {
      b.classList.toggle('is-listening', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
      b.title = on ? '停止录音' : '语音输入';
    }
  }

  // 写入 contenteditable 并主动派发 input 事件，复用已有的自增高逻辑
  function setText(text){
    var el = inputEl(); if (!el) return;
    el.innerText = text;
    el.dispatchEvent(new Event('input', {bubbles:true}));
    try {
      var r = document.createRange(); r.selectNodeContents(el); r.collapse(false);
      var s = window.getSelection(); s.removeAllRanges(); s.addRange(r);
    } catch (_) {}
  }

  document.addEventListener('click', function(e){
    var btn = e.target.closest && e.target.closest('#mic-button');
    if (!btn) return;
    e.preventDefault();

    if (listening) { if (rec) { try { rec.stop(); } catch (_) {} } setListening(false); return; }
    if (!SR) { toast('当前浏览器不支持语音输入，请用 Chrome 或 Edge', true); return; }
    if (!inputEl()) return;

    if (!rec) {
      rec = new SR();
      rec.lang = 'zh-CN';
      rec.continuous = false;        // 说完自动结束，符合"按一下说一句"的习惯
      rec.interimResults = true;     // 边说边上屏，用户能立刻看到识别结果
      rec.maxAlternatives = 1;

      rec.onstart = function(){
        var el = inputEl();
        baseText = el ? (el.innerText || '').trim() : '';
        setListening(true);
        toast('正在听，说完自动停止；也可再点一次麦克风结束');
      };
      rec.onresult = function(ev){
        var finalText = '', interimText = '';
        for (var i = 0; i < ev.results.length; i++) {
          var t = ev.results[i][0].transcript;
          if (ev.results[i].isFinal) finalText += t; else interimText += t;
        }
        // 保留识别前已输入的内容，避免覆盖用户手动打的字
        var prefix = baseText ? (baseText + (/[。！？，,.!?\s]$/.test(baseText) ? '' : '，')) : '';
        setText(prefix + finalText + interimText);
      };
      rec.onerror = function(ev){
        setListening(false);
        var m = '语音识别失败：';
        if (ev.error === 'not-allowed' || ev.error === 'service-not-allowed') m += '请允许麦克风权限';
        else if (ev.error === 'no-speech') m += '没听清，请再试一次';
        else if (ev.error === 'network') m += '网络异常（该识别服务需要联网）';
        else m += (ev.error || '未知错误');
        toast(m, true);
      };
      rec.onend = function(){ setListening(false); };
    }

    try { rec.start(); }
    catch (_) { toast('无法启动语音输入，请检查麦克风权限', true); }
  });
})();
''')
app = FastHTML(
    hdrs=(theme_init, confirm_script, actions_script, prefill_script, error_boundary_script, composer_script, voice_script, sselink, markedlink, dompurifylink, custom_styles, md_renderer, fonts, Style(design_css)),
    live=True,
)


# 后台预热 BGE 向量模型：首次加载要走 HuggingFace 缓存校验，实测耗时可达 50 秒。
# 服务启动时异步加载，用户第一次上传简历 / 检索时就不会卡在"转圈"。
def _warmup_embedding_model():
    try:
        rag._get_encoder()
    except Exception:  # noqa: BLE001 - 预热失败不影响服务，首次使用时 rag 内部会再试
        pass


threading.Thread(target=_warmup_embedding_model, name="agent-embedding-warmup", daemon=True).start()


def get_user_id(request: Request) -> str:
    """业务 user_id：以签名的 session cookie（auth 登录态）为准，统一为 str(users.id)。

    未登录时回退到旧的 user_id cookie / 随机 uuid——仅用于无登录的单测等场景；
    线上页面/API 路由都会先经过 require_user 守卫，不会走到兜底分支。
    """
    token = request.cookies.get("session")
    parsed = auth.read_token(token) if token else None
    if parsed:
        return str(parsed[0])
    user_id = request.cookies.get("user_id")
    if not user_id:
        user_id = str(uuid.uuid4())
    return str(user_id)


def _lookup_user(token: str | None) -> dict | None:
    """同步查库版登录守卫（在线程池中执行，避免 blockbuster 拦截事件循环阻塞）。"""
    parsed = auth.read_token(token) if token else None
    if not parsed:
        return None
    user_id, token_epoch = parsed
    if not auth.token_epoch_valid(user_id, token_epoch):
        return None
    row = db.fetch_one("SELECT id, username FROM users WHERE id = ?", (user_id,))
    if row is None:
        return None
    return {"id": row["id"], "username": row["username"]}


async def require_user(request: Request) -> dict | None:
    """登录守卫：返回 {"id","username"} 或 None（未登录 / cookie 无效）。

    与 auth.get_current_user 语义一致（cookie 名 session + itsdangerous 签名），
    但把同步 sqlite 查询放到线程池执行。
    """
    return await run_in_threadpool(_lookup_user, request.cookies.get("session"))


async def _guard_page(request: Request) -> tuple[dict | None, str]:
    """页面类 GET 守卫：返回 (user, 业务 user_id)；未登录 user 为 None。"""
    user = await require_user(request)
    if user is None:
        return None, ""
    return user, str(user["id"])


def _unauthorized():
    """API 类 POST/DELETE 守卫失败：401 JSON。"""
    return JSONResponse({"error": "unauthorized", "login": "/login"}, status_code=401)


def _make_title(text: str, limit: int = 20) -> str:
    """生成会话标题：折叠空白并按长度截断，避免额外模型调用。"""
    text = " ".join((text or "").split())
    if not text:
        return "新对话"
    return text if len(text) <= limit else text[:limit] + "…"


def _short_time(iso: str) -> str:
    """把 ISO 时间转成聊天列表里的短格式（今天→时分 / 昨天 / 其它→月日）。"""
    try:
        iso_clean = str(iso).replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso_clean).astimezone().replace(tzinfo=None)
        now = datetime.now()
        if dt.date() == now.date():
            return dt.strftime("%H:%M")
        if (now.date() - dt.date()).days == 1:
            return "昨天"
        return dt.strftime("%m-%d")
    except Exception:
        return (iso or "")[:10]


async def _owns_thread(request: Request, thread_id: str) -> bool:
    """登录且为线程属主才返回 True（SSE/轮询/审批等敏感端点统一守卫）。

    线程不存在或查不到属性时按「未授权」处理，避免越权读 / 猜 UUID 探测。
    """
    if await require_user(request) is None:
        return False
    user_id = get_user_id(request)
    try:
        thread = await langgraph_client.threads.get(thread_id)
    except Exception:
        return False
    return thread is not None and thread.get("metadata", {}).get("user_id") == user_id


async def _patch_thread_meta(thread_id: str, **fields) -> None:
    """合并写线程 metadata（update 会整体替换，因此先读后合并）。"""
    try:
        thread = await langgraph_client.threads.get(thread_id)
        meta = dict((thread or {}).get("metadata") or {})
    except Exception:
        meta = {}
    meta.update({k: v for k, v in fields.items() if v is not None})
    try:
        await langgraph_client.threads.update(thread_id=thread_id, metadata=meta)
    except Exception:
        pass


def _extract_content_parts(content: Any) -> tuple[list[str], list[str]]:
    """Split message content into reasoning and visible text parts."""
    reasoning: list[str] = []
    text: list[str] = []
    if isinstance(content, str):
        if content:
            text.append(content)
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                if part:
                    text.append(part)
            elif isinstance(part, dict):
                part_type = part.get("type")
                if part_type in ("thinking", "reasoning"):
                    value = (
                        part.get("thinking")
                        or part.get("text")
                        or part.get("summary")
                    )
                else:
                    value = part.get("text") or part.get("content")
                if isinstance(value, str) and value:
                    if part_type in ("thinking", "reasoning"):
                        reasoning.append(value)
                    else:
                        text.append(value)
    return reasoning, text


def ChatMessage(msg: Dict[str, Any], idx: str | int, thread_id: str = "", last_human: str = "", meta: str = "") -> Div:
    """Render a chat message bubble."""
    is_human = msg.get("type") == "human"
    avatar_icon = "👤" if is_human else "⌬"

    reasoning_parts, text_parts = _extract_content_parts(msg.get("content"))
    content = "\n".join(text_parts).strip()
    bubble_cls = "markdown-content agent-bubble t0" if not is_human else "agent-bubble t0 whitespace-pre-line"

    bubble = Div(content, id=f"chat-content-{idx}", cls=bubble_cls)

    reasoning_block = None
    if reasoning_parts and not is_human:
        reasoning_block = Details(
            Summary(
                Span("▶", cls="arr"),
                Span("推理过程 · thinking"),
            ),
            Div("\n".join(reasoning_parts), cls="markdown-reasoning agent-reason-body"),
            cls="agent-reason",
        )

    # AI 气泡 hover 操作：复制 / 重新生成（复用 composer 重发上次用户消息）
    actions = []

    # btn 必须定义在 ChatMessage 作用域（render_actions 同级），
    # 否则第 852 行直接调用 btn() 会抛 NameError。
    def btn(label, onclick):
        return Button(
            label,
            type="button",
            onclick=onclick,
            cls="agent-mini-btn",
        )

    def render_actions(items):
        return Div(*items, cls="agent-msg-ctl")

    if is_human:
        # 编辑重发：把原问题填回输入框并聚焦，用户改完再发（不直接发送）
        _raw = msg.get("content")
        human_text = _raw if isinstance(_raw, str) else " ".join(_extract_content_parts(_raw)[1])
        edit_js = (
            "var b=document.getElementById('msg-input-div');if(!b)return;"
            "b.innerText=" + _js_string(human_text) + ";"
            "b.focus();var i=document.getElementById('msg-input');if(i)i.value=b.innerText;"
        )
        actions = [render_actions([btn("✎ 编辑重发", edit_js)])]
    else:
        copy_onclick = f"window.agentCopyText(document.getElementById('chat-content-{idx}').innerText)"
        ctl_btn = [btn("⧉ 复制", copy_onclick)]
        if thread_id and last_human:
            ctl_btn.append(
                Button(
                    "↻ 重新生成",
                    type="button",
                    data_thread=thread_id,
                    data_regen=last_human,
                    onclick="window.agentRegenerateByBtn(this)",
                    cls="agent-mini-btn",
                )
            )
        if thread_id:
            # 质量反馈：👍/👎 通过数据属性承载，避免内联 JS 被转义破坏
            ctl_btn.append(
                Button("👍", type="button", cls="agent-mini-btn", title="回答有帮助",
                       data_thread=thread_id, data_fb="up", data_idx=str(idx),
                       onclick="window.agentFeedback(this)")
            )
            ctl_btn.append(
                Button("👎", type="button", cls="agent-mini-btn", title="回答不满意",
                       data_thread=thread_id, data_fb="down", data_idx=str(idx),
                       onclick="window.agentFeedback(this)")
            )
        actions = [render_actions(ctl_btn)]
        if meta:
            actions.insert(0, Div(meta, cls="agent-meta"))

    return Div(
        Div(
            Div(avatar_icon, cls="av"),
            Div(reasoning_block, bubble, *actions, cls="col"),
            cls="agent-msg" + (" is-user" if is_human else " is-ai"),
        ),
        id=f"chat-message-{idx}",
        cls="agent-msg" + (" is-user" if is_human else " is-ai"),
    )


def ChatInputBubble(thread_id: str) -> Div:
    """Glassmorphism composer with auto-grow input and gradient send button."""
    return Div(
        Form(
            Div(
                Div(
                    "",
                    id="msg-input-div",
                    contenteditable="true",
                    data_ph="输入消息… （Enter 发送 · Shift+Enter 换行）",
                    cls="agent-input",
                ),
                Input(type="hidden", name="msg", id="msg-input"),
                cls="agent-input-wrap",
            ),
            Button(
                "🎤",
                type="button",
                id="mic-button",
                title="语音输入",
                aria_label="语音输入",
                aria_pressed="false",
                cls="agent-mic",
            ),
            Button(
                "➤",
                type="submit",
                id="send-button",
                title="发送",
                cls="agent-send",
            ),
            hx_post=f"/conversations/{thread_id}/send-message",
            hx_target="#chatlist",
            hx_swap="beforeend",
            cls="agent-composer glass-soft",
            # 内容同步到隐藏域 / 请求前注入 / 成功后清空 / 自增高，统一由全局 composer_script
            # 通过 htmx 事件钩子处理——避免 hx-on--* 属性时序问题导致“消息发不出去”。
        ),
        id="chat-input-bubble",
    )


async def ConversationList(user_id: str, current_thread_id: str, username: str = "", page: str = "chat") -> Div:
    """Render the glassmorphism sidebar of conversations.

    Now supports: 按日期分组、置顶/归档、内联重命名、客户端实时搜索、
    工作区导航（简历/职位/知识库/面试/看板）与登录态底栏。
    """
    threads = await langgraph_client.threads.search(
        metadata={"user_id": user_id}, limit=100, offset=0
    )

    def _render_item(thread: Dict[str, Any], i: int, archived: bool = False) -> Div:
        thread_id = thread["thread_id"]
        is_active = thread_id == current_thread_id
        meta = thread.get("metadata") or {}
        title = meta.get("title") or f"Thread {i+1}"
        snippet = (meta.get("snippet") or "").strip()
        pending = bool(meta.get("pending_approval"))
        pinned = bool(meta.get("pinned"))
        right_slot = (
            Span("待审批", cls="agent-badge-warn")
            if pending
            else Span(_short_time(thread.get("created_at", "")), cls="time")
        )
        search_text = (title + " " + snippet).strip().lower()

        # hover 操作：重命名 / 置顶 / 归档 / 删除（归档项显示「恢复」）
        pin_label = "取消置顶" if pinned else "置顶"
        pin_btn = (
            f"agentToggleMeta('{thread_id}','pinned',{'false' if pinned else 'true'})"
        )
        if archived:
            arch_label, arch_btn_txt = "恢复会话", "📂"
            arch_onclick = f"agentToggleMeta('{thread_id}','archived','false')"
        else:
            arch_label, arch_btn_txt = "归档", "🗂"
            arch_onclick = f"agentToggleMeta('{thread_id}','archived','true')"
        act_row = Div(
            Button("✎", type="button", title="重命名",
                   onclick=f"agentRenameThread('{thread_id}')", cls="agent-act-btn"),
            Button("📌" if not pinned else "📍", type="button", title=pin_label,
                   onclick=pin_btn, cls="agent-act-btn"),
            Button(arch_btn_txt, type="button", title=arch_label,
                   onclick=arch_onclick, cls="agent-act-btn"),
            Button("🗑", type="button", title="删除会话",
                   onclick=(
                       "agentConfirm('该会话及其消息将被永久删除，确定继续吗？', function(){"
                       f"fetch('/conversations/{thread_id}/delete',{{method:'DELETE'}})"
                       ".then(function(r){ if(r.ok){"
                       + ("location.href='/';" if is_active else "location.reload();")
                       + " } else { window.agentToast('删除失败', true); } });"
                       "});"
                   ),
                   cls="agent-act-btn danger"),
            cls="agent-item-act",
        )

        return Div(
            A(
                Span("🧠", cls="ic"),
                Div(
                    Div(
                        Div(title, cls="agent-item-title"),
                        cls="agent-title-row",
                    ),
                    Span(snippet, cls="agent-item-snippet"),
                    cls="tt",
                ),
                right_slot,
                href=f"/conversations/{thread_id}",
                cls="agent-item" + (" active" if is_active else "") + (" pinned" if pinned else ""),
            ),
            act_row,
            cls="agent-item-wrap",
            data_thread=thread_id,
            data_search=search_text,
        )

    # 分类与排序
    pinned, active, archived = [], [], []
    for i, thread in enumerate(threads):
        meta = thread.get("metadata") or {}
        if meta.get("archived"):
            archived.append((thread, i))
        elif meta.get("pinned"):
            pinned.append((thread, i))
        else:
            active.append((thread, i))
    pinned.sort(key=lambda t: t[0].get("created_at", ""), reverse=True)
    active.sort(key=lambda t: t[0].get("created_at", ""), reverse=True)
    archived.sort(key=lambda t: t[0].get("created_at", ""), reverse=True)

    # 日期分组（置顶单独一组）
    groups: list = []
    if pinned:
        groups.append((Span("⌖ 已置顶", cls="agent-sm block"), [_render_item(t, i) for t, i in pinned]))

    _today, _yest, _old = [], [], []
    for t, i in active:
        try:
            iso_clean = str(t.get("created_at", "")).replace("Z", "+00:00")
            dt = datetime.fromisoformat(iso_clean).astimezone().replace(tzinfo=None)
            now = datetime.now()
            if dt.date() == now.date():
                _today.append((t, i))
            elif (now.date() - dt.date()).days == 1:
                _yest.append((t, i))
            else:
                _old.append((t, i))
        except Exception:
            _old.append((t, i))
    for label, bucket in (("今天", _today), ("昨天", _yest), ("更早", _old)):
        if bucket:
            groups.append((Span(label, cls="agent-sm block"), [_render_item(t, i) for t, i in bucket]))

    groups_flat = []
    for g_label, g_items in groups:
        groups_flat.append(g_label)
        groups_flat.extend(g_items)

    archived_section = None
    if archived:
        archived_section = Details(
            Summary(f"🗂  归档（{len(archived)}）"),
            *[_render_item(t, i, archived=True) for t, i in archived],
            cls="agent-arch",
        )

    no_result = Div("没有匹配的会话", cls="agent-noresult")

    search_box = Div(
        "🔍",
        Input(type="text", id="sidebar-search", placeholder="搜索会话标题或摘要…"),
        Button("✕", type="button", cls="cls", id="sidebar-search-cls", onclick="clearSearch()"),
        cls="agent-search glass-soft",
    )

    def _nav_item(icon, label, href, key):
        return A(
            Span(icon, cls="ic"),
            Span(label, cls="tt"),
            href=href,
            cls="agent-item" + (" active" if page == key else ""),
        )

    nav = Div(
        _nav_item("💬", "新对话", "/new-thread", "chat"),
        _nav_item("📄", "简历", "/resumes", "resumes"),
        _nav_item("💼", "职位 / JD", "/jobs", "jobs"),
        _nav_item("📚", "知识库", "/kb", "kb"),
        _nav_item("🎤", "面试记录", "/interviews", "interviews"),
        _nav_item("📊", "指标看板", "/dashboard", "dashboard"),
        cls="agent-nav",
    )

    return Div(
        Div(
            Div(
                Div("⌬", cls="agent-orb"),
                Div(Span("Agent Console"), Span("Supervisor · Worker", cls="agent-brand-sub")),
                cls="agent-brand",
            ),
            A("＋  新对话", href="/new-thread", cls="agent-new"),
            nav,
            search_box,
            Div(
                *groups_flat,
                archived_section,
                no_result,
                cls="agent-scroll",
            ),
            Div(
                Span("●", cls="dot"),
                Span(username or "访客", cls="tt"),
                A("退出", href="/logout", cls="agent-logout") if username else A("登录", href="/login", cls="agent-logout"),
                cls="agent-side-foot glass-soft",
            ),
            cls="agent-sidebar",
        ),
        sidebar_script,
        id="sidebar",
    )


@app.get("/")  # type: ignore
async def root(request: Request):
    """Redirect to the user's most recent conversation, or a new one if none exists.

    Reusing the latest thread (instead of always minting a new uuid) avoids
    accumulating empty conversations on every visit.
    """
    user, _uid = await _guard_page(request)
    if user is None:
        return RedirectResponse("/login", status_code=302)
    user_id = get_user_id(request)
    threads = await langgraph_client.threads.search(
        metadata={"user_id": user_id}, limit=20, offset=0
    )
    if threads:
        latest = sorted(
            threads, key=lambda t: t.get("created_at", ""), reverse=True
        )[0]["thread_id"]
        thread_id = latest
    else:
        thread_id = str(uuid.uuid4())
    response = RedirectResponse(f"/conversations/{thread_id}", status_code=302)
    response.set_cookie(key="user_id", value=user_id, httponly=True)
    return response


@app.get("/conversations/{thread_id}")  # type: ignore[misc]
async def conversation(thread_id: str, request: Request):
    """Display the chat interface for a specific conversation.

    Shows message history and handles new message streaming.
    """
    user, _uid = await _guard_page(request)
    if user is None:
        return RedirectResponse("/login", status_code=302)
    user_id = get_user_id(request)

    # Create thread with user_id in metadata
    await langgraph_client.threads.create(
        thread_id=thread_id, if_exists="do_nothing", metadata={"user_id": user_id}
    )

    # 归属校验：非本用户的既有线程一律 404，阻断按 UUID 越权读他人会话
    try:
        existing = await langgraph_client.threads.get(thread_id)
        if existing and existing.get("metadata", {}).get("user_id") not in (None, user_id):
            return JSONResponse({"error": "not found"}, status_code=404)
    except Exception:
        pass

    # Fetch thread state
    state = None
    try:
        state = await langgraph_client.threads.get_state(thread_id)
        values = state["values"]
        if isinstance(values, list):
            messages = values[-1]["messages"]
        else:
            messages = values["messages"]
    except Exception as e:  # noqa: BLE001
        _log(f"conversation: 读取线程状态失败 thread={thread_id}: {e}")
        messages = []

    # 待审批恢复：刷新/重进会话时把中断的审批重新呈现，避免流程“悬空”
    pending_approval = None
    if state:
        for it in (state.get("interrupts") or []):
            val = it.get("value", {}) if isinstance(it, dict) else {}
            if isinstance(val, dict) and val.get("type") == "sensitive_tool_approval":
                pending_approval = val
                break
    # ?run=：审批恢复后跳回本页，用占位气泡继续流式展示该 run
    active_run_id = (request.query_params.get("run") or "").strip() or None

    # 最近一条用户消息（供 AI 气泡「重新生成」复用）
    last_human = next(
        (m.get("content", "") for m in reversed(messages) if isinstance(m, dict) and m.get("type") == "human"),
        "",
    )
    if isinstance(last_human, list):
        last_human = " ".join(
            str(p.get("text") or p.get("content") or "") if isinstance(p, dict) else str(p)
            for p in last_human
        )

    # Token 估算（本地近似，v1）：整条会话字符数 ≈ token 数（中文约 1:1）
    msg_meta = ""
    ai_idx = None
    if messages:
        ai_idx = max(
            (i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("type") == "ai"),
            default=None,
        )
        total_chars = sum(
            len(str(m.get("content", ""))) for m in messages if isinstance(m, dict)
        )
        if total_chars:
            est = max(1, round(total_chars / 2 / 1000, 1))
            msg_meta = f"会话估算约 {est}k tokens（近似） · 共 {len(messages)} 条消息"

    # Main chat content (glass header + message list + composer)
    chat_content = Div(
        Div(
            Div(
                Button(
                    "☰",
                    type="button",
                    title="打开侧边栏",
                    aria_label="打开侧边栏",
                    onclick="document.getElementById('sidebar').classList.toggle('open');",
                    cls="agent-iconbtn agent-menu-btn",
                ),
                Div(
                    Div("Agent Console", cls="hc-title"),
                    Div(f"会话 · {thread_id[:8]} · Supervisor → Worker", cls="hc-sub"),
                    cls="tt",
                ),
                cls="agent-header-left",
            ),
            Div(
                Span(Span("●", cls="bdot"), "agent · 就绪", cls="agent-status"),
                Button("＋", type="button", title="新对话", aria_label="新对话", onclick="location.href='/new-thread'", cls="agent-iconbtn"),
                A("◈", href="/dashboard", title="运行统计", aria_label="查看运行统计", cls="agent-iconbtn", style="display:grid;place-items:center;text-decoration:none;"),
                Button("◐", type="button", id="theme-toggle", title="切换深浅色", aria_label="切换深浅色",
                   onclick="window.agentToggleTheme()",
                   cls="agent-iconbtn"),
                cls="agent-acts",
            ),
            cls="agent-header",
        ),
        Div(
            *([WelcomePanel(thread_id)] if not messages else [
                   ChatMessage(msg, i, thread_id, last_human, msg_meta if i == ai_idx else "")
                   for i, msg in enumerate(messages)
               ]),
            *([PendingApproval(thread_id, pending_approval)] if pending_approval else []),
            *([AssistantMessagePlaceholder(thread_id, active_run_id, last_human)] if active_run_id else []),
            id="chatlist",
            cls="agent-chat",
        ),
        *([QuickActions(thread_id)] if messages else []),
        ChatInputBubble(thread_id),
        cls="agent-main",
    )

    page = Div(
        Div(
            Span(cls="b1"), Span(cls="b2"), Span(cls="b3"),
            cls="agent-blobs",
        ),
        Div(
            await ConversationList(user_id, thread_id, username=user.get("username", ""), page="chat"),
            Div(
                "",
                id="sidebar-resizer",
                cls="agent-resizer",
            ),
            chat_content,
            cls="agent-body",
        ),
        cls="agent-root",
    )
    return (
        Title(
            "Agent Console · Chat",
        ),
        page,
    )


@app.get("/new-thread")  # type: ignore[misc]
async def new_thread(request: Request):
    """Create a new conversation thread.

    Redirects to the new thread's conversation page.
    """
    user, _uid = await _guard_page(request)
    if user is None:
        return RedirectResponse("/login", status_code=302)
    thread_id = str(uuid.uuid4())
    user_id = get_user_id(request)
    response = RedirectResponse(f"/conversations/{thread_id}", status_code=302)
    response.set_cookie(key="user_id", value=user_id, httponly=True)
    return response


@app.delete("/conversations/{thread_id}/delete")  # type: ignore[misc]
async def delete_conversation(thread_id: str, request: Request):
    """Delete a conversation thread owned by the current user.

    Returns 404 if the thread does not exist or belongs to another user.
    """
    if await require_user(request) is None:
        return _unauthorized()
    user_id = get_user_id(request)
    try:
        thread = await langgraph_client.threads.get(thread_id)
    except Exception:
        thread = None
    if not thread or thread.get("metadata", {}).get("user_id") != user_id:
        return JSONResponse({"error": "not found"}, status_code=404)
    await langgraph_client.threads.delete(thread_id)
    return JSONResponse({"ok": True})


@app.post("/conversations/{thread_id}/meta")  # type: ignore[misc]
async def update_conversation_meta(thread_id: str, request: Request):
    """更新会话元数据（重命名 / 置顶 / 归档）。仅会话主人可操作。

    body: {"title"?: str, "pinned"?: bool, "archived"?: bool}
    """
    if await require_user(request) is None:
        return _unauthorized()
    user_id = get_user_id(request)
    try:
        thread = await langgraph_client.threads.get(thread_id)
    except Exception:
        thread = None
    if not thread or thread.get("metadata", {}).get("user_id") != user_id:
        return JSONResponse({"error": "not found"}, status_code=404)

    try:
        data = await request.json()
    except Exception:
        data = {}
    fields = {}
    title = (data.get("title") or "").strip()
    if "title" in data and title:
        fields["title"] = title
    if "pinned" in data:
        fields["pinned"] = bool(data.get("pinned"))
    if "archived" in data:
        fields["archived"] = bool(data.get("archived"))
    await _patch_thread_meta(thread_id, **fields)
    return JSONResponse({"ok": True})


def WelcomePanel(thread_id: str) -> Div:
    """空会话引导页：品牌语 + 建议问题卡片，点击卡片即填充并发送。"""
    suggestions = [
        ("📋", "帮我解析这个 JD", "JD 解析 · 匹配分析"),
        ("📝", "生成面试预测题", "职位 + 简历出题"),
        ("🔎", "搜索：最近一周的 AI 重磅新闻", "Tavily 联网搜索"),
        ("🧠", "记住：我在准备大厂后端面试", "长期记忆"),
    ]
    cards = [
        Button(
            Div(Span(icon, cls="sug-ic"), cls="agent-sugg-head"),
            Div(text, cls="agent-sugg-txt"),
            Div(tag, cls="agent-sugg-tag"),
            type="button",
            data_txt=text,
            aria_label=f"发送建议：{text}",
            onclick=(
                "var b=document.getElementById('msg-input-div');if(!b)return;"
                "b.innerText=this.dataset.txt;"
                "var h=document.getElementById('msg-input');if(h)h.value=b.innerText;"
                "var s=document.getElementById('send-button');if(s)s.click();"
            ),
            cls="agent-sugg-card glass-soft",
        )
        for icon, text, tag in suggestions
    ]
    # 演示流水线：前两步跳业务页准备素材，后两步直接发聊天指令
    demo_steps = [
        ("1", "上传简历", "/resumes", None),
        ("2", "录入 JD", "/jobs", None),
        ("3", "解析 + 匹配", None, "基于我已确认的职位和简历，做一次匹配分析。"),
        ("4", "模拟面试", None, "开始模拟面试"),
    ]
    step_nodes = []
    for num, label, href, cmd in demo_steps:
        if href:
            node = A(
                Span(num, cls="n"), label,
                href=href, cls="agent-demo-step", aria_label=f"演示步骤 {num}：{label}",
            )
        else:
            node = Button(
                Span(num, cls="n"), label,
                type="button", cls="agent-demo-step", aria_label=f"演示步骤 {num}：{label}",
                data_txt=cmd or "",
                onclick=(
                    "var b=document.getElementById('msg-input-div');if(!b)return;"
                    "b.innerText=this.dataset.txt;"
                    "var h=document.getElementById('msg-input');if(h)h.value=b.innerText;"
                    "var s=document.getElementById('send-button');if(s)s.click();"
                ),
            )
        step_nodes.append(node)

    demo_bar = Div(
        Div(Span("▶", cls="sug-ic"), " 5 分钟演示动线", cls="agent-demo-hd"),
        Div(*step_nodes, cls="agent-demo-steps"),
        Div("先在左侧「简历」「职位 / JD」上传素材，再从第 3 步开始点；每步都能接着改。",
            cls="agent-demo-note"),
        cls="agent-demo glass-soft",
    )

    return Div(
        Div("⌬", cls="agent-orb hero"),
        Div("你好，我是 Agent Console", cls="agent-hero-title"),
        Div(
            "Supervisor 分派领域 Worker：JD 解析 · 简历匹配 · 出题 · 模拟面试 · RAG 检索",
            cls="agent-hero-sub",
        ),
        demo_bar,
        Div(*cards, cls="agent-sugg-grid"),
        cls="agent-hero",
    )


def QuickActions(thread_id: str) -> Div:
    """对话页快捷操作条：把「口令式」指令变成可点按钮，降低新用户上手成本。

    auto=True 的按钮点击后直接发送；auto=False 的只预填内容并聚焦输入框，
    等待用户补充（如 JD 原文、搜索关键词），避免发出半截指令。
    """
    actions = [
        ("📋 解析 JD", "请帮我解析这段职位描述，并提取结构化信息：\n", False, None),
        ("🔎 联网搜索", "帮我联网搜索：", False, None),
        ("🎯 匹配分析", "基于我已确认的职位和简历，做一次匹配分析。", True, None),
        ("📝 生成面试题", "根据我的职位和简历，生成面试预测题。", True, None),
        ("🎤 出题 + 模拟面试", "根据我的职位和简历，生成面试预测题。", True,
         "开始模拟面试"),
        ("📊 生成评估报告", "生成面试报告", True, None),
    ]
    btns = []
    for label, text, auto, chain in actions:
        tail = (
            # 走“点击发送按钮”这条与手动发送完全一致的路径，确保内容被正确提交
            "var s=document.getElementById('send-button');if(s){s.click();}"
            if auto
            else "b.dispatchEvent(new Event('input',{bubbles:true}));"
        )
        # 链式按钮：先存下一条指令，等本条成功后 composer_script 自动接着发
        chain_js = (
            "try{sessionStorage.setItem('agent_chain_next',this.dataset.chain);}catch(_){}"
            if chain else ""
        )
        btns.append(
            Button(
                label,
                type="button",
                data_txt=text,
                data_chain=chain or "",
                onclick=(
                    "var b=document.getElementById('msg-input-div');if(!b)return;"
                    "b.innerText=this.dataset.txt;b.focus();" + chain_js + tail
                ),
                cls="agent-mini-btn",
            )
        )
    return Div(
        *btns,
        cls="agent-quickbar",
        # 与 composer 内容左边缘对齐（composer: margin:0 20px + padding 12px）
        style="display:flex;gap:8px;flex-wrap:wrap;margin:0 20px;padding:2px 12px 8px;",
    )


def _streaming_script(
    thread_id: str,
    run_id: str,
    content_id: str,
    reasoning_id: str,
    details_id: str,
    approval_id: str,
    tools_id: str,
    status_id: str,
    last_human: str = "",
) -> Script:
    """Build the EventSource script that separates reasoning from the answer."""
    js = r"""
(() => {
  const answerEl = document.getElementById("__CONTENT_ID__");
  const reasoningEl = document.getElementById("__REASONING_ID__");
  const detailsEl = document.getElementById("__DETAILS_ID__");
  const approvalEl = document.getElementById("__APPROVAL_ID__");
  const toolsEl = document.getElementById("__TOOLS_ID__");
  const statusEl = document.getElementById("__STATUS_ID__");
  if (!answerEl || !reasoningEl || !detailsEl || !approvalEl || !statusEl) return;
  let answerText = "";
  let reasoningText = "";
  let currentRunId = "__RUN_ID__";
  let stream = null;
  let done = false;
  let gotAnswer = false;
  let startedAt = Date.now();
  // 最近一条用户消息：出错/中断时“重试/继续”会复用它重新发起（复用重新生成机制）
  const lastHuman = __LAST_HUMAN__;

  // 生成状态条：向用户明确“仍在工作”，避免误以为卡住
  const setStatus = (label) => {
    const txt = statusEl.querySelector(".agent-status-txt");
    if (txt) txt.textContent = label;
    statusEl.style.display = "flex";
  };
  const hideStatus = () => { statusEl.style.display = "none"; };

  const showTool = (raw) => {
    if (!toolsEl) return;
    let name = "tool", result = "";
    try { const d = JSON.parse(raw); name = d.name || name; result = d.result || ""; }
    catch (_) {}
    const chip = document.createElement("div");
    chip.className = "agent-tool-chip";
    const head = `<span class="tool-dot"></span><b>${escapeHtml(name)}</b>`;
    if (result.length > 140) {
      // 长结果（如 RAG 检索证据）默认折叠，可展开查看完整内容与来源，支持溯源
      chip.innerHTML = head +
        `<details class="agent-tool-detail"><summary>查看完整结果（含来源）</summary>` +
        `<pre>${escapeHtml(result)}</pre></details>`;
    } else {
      chip.innerHTML = head + (result ? `<p>${escapeHtml(result)}</p>` : "");
    }
    toolsEl.appendChild(chip);
  };

  const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[ch]));

  const render = () => {
    const md = window.marked;
    const purify = window.DOMPurify || null;
    if (md) {
      let html = md.parse(answerText, { breaks: true });
      if (purify) html = purify.sanitize(html);
      answerEl.innerHTML = html;
      let rhtml = md.parse(reasoningText, { breaks: true });
      if (purify) rhtml = purify.sanitize(rhtml);
      reasoningEl.innerHTML = rhtml;
    } else {
      answerEl.textContent = answerText;
      reasoningEl.textContent = reasoningText;
    }
    if (answerText && answerEl.style.display === "none") {
      answerEl.style.display = "";
      const loader = answerEl.previousElementSibling;
      if (loader && loader.classList.contains("agent-typing")) loader.style.display = "none";
    }
    detailsEl.style.display = reasoningText.trim() ? "" : "none";
    // 自动跟随：内容增长时若用户已在底部附近，则保持贴底滚动（长回答不再需要手动下拉）
    const scroller = document.getElementById("chatlist");
    if (scroller) {
      const nearBottom = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 160;
      if (nearBottom) scroller.scrollTop = scroller.scrollHeight;
    }
  };

  const showApproval = (payload) => {
    if (!answerText) {
      answerEl.innerHTML = "";
      answerEl.style.display = "none";
      const l = answerEl.previousElementSibling;
      if (l && l.classList.contains("agent-typing")) l.style.display = "none";
    }
    const toolLines = (payload.tool_calls || []).map((tc) => {
      const args = tc.args ? JSON.stringify(tc.args) : "";
      return `call <span style="color:var(--brand-gold)">${escapeHtml(tc.name)}</span>${
        args ? ` — ${escapeHtml(args)}` : ""
      }`;
    }).join("\n");
    approvalEl.innerHTML = `
      <div class="agent-mask" style="position:fixed">
        <div class="agent-approval glass">
          <div class="ahead">
            <div class="agent-shield">🛡</div>
            <div><b>敏感操作 · 请人工审核</b><span>interrupt() · 流程已在此节点暂停</span></div>
          </div>
          <div class="why">${escapeHtml(payload.question || "是否批准执行敏感操作？")}</div>
          <div class="argbox">${toolLines || "（无参数信息）"}</div>
          <div class="btnrow">
            <button type="button" class="approval-btn agent-btn stop" data-decision="reject">✕ 拒绝 · 回退</button>
            <button type="button" class="approval-btn agent-btn resume" data-decision="approve">✓ 批准执行</button>
          </div>
        </div>
      </div>`;
    approvalEl.classList.remove("hidden");
    approvalEl.querySelectorAll(".approval-btn").forEach((btn) => {
      btn.addEventListener("click", () => decide(btn.dataset.decision));
    });
  };

  const decide = async (decision) => {
    approvalEl.querySelectorAll(".approval-btn").forEach((btn) => { btn.disabled = true; });
    try {
      const res = await fetch("/conversations/__THREAD_ID__/approve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_id: currentRunId, decision })
      });
      if (!res.ok) throw new Error("resume failed");
      const data = await res.json();
      approvalEl.classList.add("hidden");
      approvalEl.innerHTML = "";
      currentRunId = data.run_id;
      openStream(currentRunId);
    } catch (err) {
      approvalEl.querySelectorAll(".approval-btn").forEach((btn) => { btn.disabled = false; });
      approvalEl.innerHTML = '<div class="text-red-600 text-xs">恢复执行失败，请重试</div>';
    }
  };

  const removeStopButton = (id = currentRunId) => {
    const btn = document.getElementById(`stop-btn-${id}`);
    if (btn) btn.remove();
  };

  const removeResumeButton = (id = currentRunId) => {
    const btn = document.getElementById(`resume-btn-${id}`);
    if (btn) btn.remove();
  };

  // 出错/中断后可一键重试：复用最近一条用户消息重新发起（复用 agentRegenerate 机制）
  const showRetry = (label) => {
    if (document.getElementById(`retry-btn-${currentRunId}`)) return;
    const box = document.createElement("div");
    box.className = "agent-retry";
    box.style.marginTop = "8px";
    const b = document.createElement("button");
    b.type = "button";
    b.id = `retry-btn-${currentRunId}`;
    b.className = "agent-btn resume";
    b.textContent = label || "↻ 重试";
    b.addEventListener("click", () => {
      if (lastHuman) { window.agentRegenerate("__THREAD_ID__", lastHuman); }
      else if (window.agentToast) { window.agentToast("没有可重发的消息", true); }
    });
    box.appendChild(b);
    const container = answerEl.closest(".col");
    if (container) container.appendChild(box);
  };

  const showError = (raw) => {
    let m = "生成失败，请稍后重试。";
    let detail = "";
    let retryable = true;
    try {
      const d = JSON.parse(raw);
      if (d && d.message) m = d.message;
      if (d && d.detail) detail = d.detail;
      if (d && d.retryable === false) retryable = false;
    } catch (_) { if (raw) m = raw; }
    answerEl.innerHTML = `<div class="agent-error glass">⚠ ${escapeHtml(m)}`
      + (detail
          ? `<details class="agent-err-detail"><summary>技术细节</summary><code>${escapeHtml(detail)}</code></details>`
          : "")
      + `</div>`;
    answerEl.style.display = "";
    const l = answerEl.previousElementSibling;
    if (l && l.classList.contains("agent-typing")) l.style.display = "none";
    hideStatus();
    removeStopButton();
    if (retryable) showRetry("↻ 重试");
  };

  // 完成后收尾：展示本轮用时 + 复制回答；若用户已切走则做完成提示
  const notifyDone = () => {
    document.title = "✅ 回复已完成 · Agent Console";
    try {
      if (window.Notification && Notification.permission === "granted") {
        new Notification("Agent Console", { body: "本轮回复已生成完成" });
      }
    } catch (_) {}
  };

  const finalize = () => {
    const container = answerEl.closest(".col");
    const secs = ((Date.now() - startedAt) / 1000).toFixed(1);
    if (container && !container.querySelector(".agent-run-meta")) {
      const meta = document.createElement("div");
      meta.className = "agent-meta agent-run-meta";
      meta.textContent = `⏱ 本轮生成用时 ${secs}s`;
      container.appendChild(meta);
    }
    if (container && (answerText || "").trim() && !document.getElementById(`copy-btn-${currentRunId}`)) {
      const box = document.createElement("div");
      box.className = "agent-ctl";
      const b = document.createElement("button");
      b.type = "button";
      b.id = `copy-btn-${currentRunId}`;
      b.className = "agent-mini-btn";
      b.textContent = "⧉ 复制回答";
      b.addEventListener("click", () => window.agentCopyText && window.agentCopyText(answerEl.innerText));
      box.appendChild(b);
      container.appendChild(box);
    }
    if (document.hidden) { notifyDone(); }
  };

  if (!window.__agentVisBound) {
    window.__agentVisBound = true;
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && document.title.indexOf("✅") === 0) {
        document.title = "Agent Console · Chat";
      }
    });
  }

  const reconcile = async () => {
    if (done || document.getElementById(`resume-btn-${currentRunId}`)) return;
    done = true;
    removeStopButton();
    removeResumeButton();
    if (stream) { stream.close(); stream = null; }
    if (!approvalEl.classList.contains("hidden")) return;  // 停在审批：等待用户决策
    // 断线/丢包时重试拉取终稿（final-message 内部会等待 run 结束）
    let recovered = false;
    for (let attempt = 0; attempt < 3 && !recovered; attempt++) {
      try {
        const res = await fetch("/conversations/__THREAD_ID__/final-message?run_id=" + encodeURIComponent(currentRunId));
        if (res.ok) {
          const data = await res.json();
          if (data.content) {
            answerText = data.content;
            if (data.reasoning) reasoningText = data.reasoning;
            render();
            recovered = true;
          }
        }
      } catch (err) { /* ignore */ }
      if (!recovered) await new Promise((r) => setTimeout(r, 700));
    }
    // 有产出则收尾（用时/复制/通知）；仍无产出则给出“继续生成 / 重试”，避免页面永久空白
    if (recovered || (answerText || "").trim()) {
      finalize();
    } else {
      showRetry("↻ 继续生成 / 重试");
    }
  };

  const openStream = (runId) => {
    if (stream) stream.close();
    done = false;
    gotAnswer = false;
    startedAt = Date.now();
    try { if (window.Notification && Notification.permission === "default") Notification.requestPermission(); } catch (_) {}
    setStatus("正在思考并组织回答…");
    // 底部状态条承接全程状态，隐藏原有的头部三点动画避免两套并存
    const oldTyping = answerEl.previousElementSibling;
    if (oldTyping && oldTyping.classList.contains("agent-typing")) oldTyping.style.display = "none";
    removeStopButton(runId);
    removeResumeButton(runId);

    const container = answerEl.closest(".col");
    const ctl = document.createElement("div");
    ctl.className = "agent-ctl";
    const stopBtn = document.createElement("button");
    stopBtn.id = `stop-btn-${runId}`;
    stopBtn.textContent = "⏸ 暂停思考";
    stopBtn.className = "agent-btn stop";
    ctl.appendChild(stopBtn);
    if (container) container.appendChild(ctl);

    stream = new EventSource("/conversations/__THREAD_ID__/get-message?run_id=" + encodeURIComponent(runId));
    stream.addEventListener("reasoning", (e) => {
      reasoningText += e.data;
      if (!gotAnswer) setStatus("正在思考并组织回答…");
      render();
    });
    stream.addEventListener("message", (e) => {
      gotAnswer = true;
      answerText += e.data;
      setStatus("正在生成回答…");
      render();
    });
    stream.addEventListener("tool", (e) => { setStatus("正在调用工具…"); showTool(e.data); });
    stream.addEventListener("approval", (e) => showApproval(JSON.parse(e.data)));
    stream.addEventListener("apperror", (e) => showError(e.data));
    stream.addEventListener("close", () => {
      hideStatus();
      removeStopButton(runId);
      reconcile();
      // 链式任务：上一条回答真正流完后才发下一条（出题 → 开始模拟面试）。
      // 不能用 htmx:afterRequest 判断——那只是 HTTP 受理，模型还在后台跑。
      var next = null;
      try { next = sessionStorage.getItem('agent_chain_next'); sessionStorage.removeItem('agent_chain_next'); } catch (_) {}
      if (next) {
        setTimeout(function(){
          var d = document.getElementById('msg-input-div');
          var b = document.getElementById('send-button');
          var h = document.getElementById('msg-input');
          if (d && b && !b.disabled) {
            d.innerText = next;
            if (h) h.value = next;
            d.dispatchEvent(new Event('input', {bubbles:true}));
            b.click();
          }
        }, 600);
      }
    });
    stream.addEventListener("error", () => {
      hideStatus();
      removeStopButton(runId);
      reconcile();
    });

    stopBtn.addEventListener("click", () => {
      stopBtn.textContent = "正在停止…";
      stopBtn.disabled = true;
      if (stream) { stream.close(); stream = null; }
      // 真正取消后端 run：结束后线程 next 归空、会话 busy 解除，
      // 用户即可立即在输入框提出下一个问题，不再必须等本轮跑完。
      fetch("/conversations/__THREAD_ID__/cancel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_id: currentRunId })
      }).catch(() => {});
      // run 已被取消，不存在"继续同一轮"的可能，直接进入可提问状态
      hideStatus();
      removeResumeButton(currentRunId);
      removeStopButton(currentRunId);
      done = true;
      const tip = document.createElement("div");
      tip.className = "agent-sys-note";
      tip.textContent = "已停止当前生成，已生成内容会保留；你可以直接输入下一个问题。";
      if (ctl.parentNode) ctl.parentNode.insertBefore(tip, ctl.nextSibling);
      finalize();
    });
  };

  openStream(currentRunId);
})();
"""
    return Script(
        js.replace("__CONTENT_ID__", content_id)
        .replace("__REASONING_ID__", reasoning_id)
        .replace("__DETAILS_ID__", details_id)
        .replace("__APPROVAL_ID__", approval_id)
        .replace("__TOOLS_ID__", tools_id)
        .replace("__STATUS_ID__", status_id)
        .replace("__LAST_HUMAN__", _js_string(last_human))
        .replace("__THREAD_ID__", thread_id)
        .replace("__RUN_ID__", run_id)
    )


def AssistantMessagePlaceholder(thread_id: str, run_id: str, last_human: str = "") -> Div:
    """Create a glass placeholder for streaming assistant responses."""
    content_id = f"assistant-content-{uuid.uuid4()}"
    reasoning_id = f"assistant-reasoning-{uuid.uuid4()}"
    details_id = f"assistant-reasoning-details-{uuid.uuid4()}"
    approval_id = f"assistant-approval-{uuid.uuid4()}"
    tools_id = f"assistant-tools-{uuid.uuid4()}"
    status_id = f"assistant-status-{uuid.uuid4()}"
    message_id = f"message-container-{uuid.uuid4()}"

    return Div(
        Div(
            Div("⌬", cls="av"),
            Div(
                Details(
                    Summary(
                        Span("▶", cls="arr"),
                        Span("推理过程 · thinking"),
                    ),
                    Div("", id=reasoning_id, cls="markdown-reasoning agent-reason-body"),
                    id=details_id,
                    cls="agent-reason",
                    style="display: none",
                ),
                Div(
                    Span("", cls="t1"),
                    Span("", cls="t2"),
                    Span("", cls="t3"),
                    cls="agent-typing",
                ),
                Div(
                    "",  # 流式答案会填充到这里
                    id=content_id,
                    cls="agent-bubble t0 markdown-content",
                    style="display:none;",
                ),
                Div(
                    Span("", cls="dot"),
                    Span("正在思考并组织回答…", cls="agent-status-txt"),
                    id=status_id,
                    cls="agent-stream-status",
                ),
                Div(
                    "",
                    id=tools_id,
                    cls="agent-tools",
                ),
                Div(
                    "",
                    id=approval_id,
                    cls="hidden",
                ),
                _streaming_script(
                    thread_id,
                    run_id,
                    content_id,
                    reasoning_id,
                    details_id,
                    approval_id,
                    tools_id,
                    status_id,
                    last_human,
                ),
                cls="col",
            ),
            cls="agent-msg is-ai",
            id=message_id,
        ),
        # 成功受理的专用标记：前端据此判断“消息已受理”才清空输入框
        data_agent_accepted="1",
    )


def PendingApproval(thread_id: str, payload: dict) -> Div:
    """待审批卡片：刷新/重进会话时重新呈现未决的 HITL 审批，避免流程“悬空”。

    批准/拒绝后携带返回的 run_id 跳回本页（?run=），复用流式占位气泡展示后续生成。
    """
    calls = payload.get("tool_calls") or []
    lines = []
    for tc in calls:
        args = tc.get("args")
        lines.append(
            "call "
            + str(tc.get("name", ""))
            + ((" — " + json.dumps(args, ensure_ascii=False)) if args else "")
        )
    arg_text = "\n".join(lines) or "（无参数信息）"

    def _decide_js(decision: str) -> str:
        return (
            "var b=this;b.disabled=true;"
            "fetch('/conversations/" + thread_id + "/approve',{method:'POST',"
            "headers:{'Content-Type':'application/json'},"
            "body:JSON.stringify({decision:'" + decision + "'})})"
            ".then(function(r){return r.json();})"
            ".then(function(x){if(x&&x.run_id){"
            "location.href='/conversations/" + thread_id + "?run='+encodeURIComponent(x.run_id);"
            "}else{location.reload();}})"
            ".catch(function(){b.disabled=false;"
            "window.agentToast&&window.agentToast('恢复失败，请重试',true);});"
        )

    return Div(
        Div(
            Div("🛡", cls="agent-shield"),
            Div(
                Div("敏感操作 · 请人工审核", style="font-weight:600;"),
                Div(
                    payload.get("question") or "是否批准执行敏感操作？",
                    cls="agent-status-txt",
                    style="white-space:pre-wrap;",
                ),
            ),
            style="display:flex;gap:10px;align-items:flex-start;",
        ),
        Div(
            arg_text,
            cls="mono",
            style="white-space:pre-wrap;margin-top:8px;color:var(--text-2);font-size:.74rem;",
        ),
        Div(
            Button("✕ 拒绝 · 回退", type="button", cls="agent-btn stop", onclick=_decide_js("reject")),
            Button("✓ 批准执行", type="button", cls="agent-btn resume", onclick=_decide_js("approve")),
            cls="agent-ctl",
        ),
        cls="biz-card glass",
    )


@app.post("/conversations/{thread_id}/send-message")  # type: ignore[misc]
async def send_message(request: Request, thread_id: str):
    """Handle sending a new message in a conversation.

    Returns the user message, assistant placeholder, and new input field.
    """
    if await require_user(request) is None:
        return _unauthorized()
    form_data = await request.form()
    msg = form_data.get("msg", "")

    if not msg or msg.isspace():
        return None, None

    # C.3 本地限流（返回剩余等待时间，让用户知道还要等多久）
    user_id = get_user_id(request)
    wait_s = _rate_limited(user_id)
    if wait_s > 0:
        return (
            Div(
                f"⏳ 发送太频繁，请约 {int(wait_s) + 1} 秒后再试（60 秒内最多 {_SEND_RATE_LIMIT} 条）。"
                "已为你保留输入内容，稍后直接发送即可。",
                cls="agent-sys-note",
            ),
            None,
        )

    # C.2 同会话防重入：会话已在生成或停在审批时，拒绝再次发送
    try:
        busy_state = await langgraph_client.threads.get_state(thread_id)
        busy_next = busy_state.get("next") or [] if busy_state else []
    except Exception as e:  # noqa: BLE001
        _log(f"send_message: 读取线程状态失败 thread={thread_id}: {e}")
        busy_next = []
    if busy_next:
        return (
            Div(
                "⏳ 当前会话正在生成（或停在审批）：请等本轮结束，"
                "或点下方「⏸ 暂停思考」结束本轮后再发。已为你保留输入内容。",
                cls="agent-sys-note",
            ),
            None,
        )

    # 会话标题 & 摘要：仅首次发消息时写标题，每次更新摘要
    try:
        thread = await langgraph_client.threads.get(thread_id)
        meta_now = dict((thread or {}).get("metadata") or {})
    except Exception:
        meta_now = {}
    if not meta_now.get("title"):
        meta_now["title"] = _make_title(msg)
    meta_now["snippet"] = " ".join(msg.split())[:60]
    try:
        await langgraph_client.threads.update(thread_id=thread_id, metadata=meta_now)
    except Exception as e:  # noqa: BLE001
        _log(f"send_message: 更新会话标题/摘要失败 thread={thread_id}: {e}")

    user_msg_div = ChatMessage(
        {"type": "human", "content": msg}, f"user-{uuid.uuid4()}"
    )
    run = await langgraph_client.runs.create(
        thread_id=thread_id,
        assistant_id="agent",
        input={
            "messages": [{"type": "human", "content": msg}],
            "user_id": get_user_id(request),
        },
        stream_mode="messages-tuple",
    )
    run_id = run["run_id"]
    assistant_placeholder = AssistantMessagePlaceholder(thread_id, run_id, last_human=msg)
    return user_msg_div, assistant_placeholder


def _sse_lines(value: str) -> str:
    """Encode a string as one or more SSE data lines."""
    return "\n".join(f"data: {line}" for line in value.split("\n"))


async def message_generator(thread_id: str, run_id: str) -> AsyncGenerator[str, None]:
    """Stream assistant responses via SSE.

    Reasoning chunks are sent as `reasoning` events and visible answer text
    as `message` events. A `close` event is always sent so the frontend never
    waits forever, even if streaming fails halfway.
    """
    stream_error = None
    try:
        async for chunk in langgraph_client.runs.join_stream(
            thread_id, run_id, stream_mode="messages-tuple"
        ):
            if chunk.event == "messages":
                for chunk_msg in chunk.data:
                    mtype = chunk_msg.get("type")
                    if mtype == "tool":
                        # 工具调用结果：用作 UI 上的“工具卡”，不直接混进正文
                        name = chunk_msg.get("name", "")
                        res = " ".join((chunk_msg.get("content") or "").split())
                        # 携带更完整的工具结果（含 RAG 来源标注），前端默认折叠、可展开溯源
                        yield (
                            "event: tool\n"
                            f"data: {json.dumps({'name': name, 'result': res[:1600]}, ensure_ascii=False)}\n\n"
                        )
                        continue
                    reasoning_parts, text_parts = _extract_content_parts(
                        chunk_msg.get("content", "")
                    )
                    for part in reasoning_parts:
                        if part:
                            yield f"event: reasoning\n{_sse_lines(part)}\n\n"
                    for part in text_parts:
                        if part:
                            yield f"event: message\n{_sse_lines(part)}\n\n"
    except Exception as exc:
        stream_error = exc

    # 流结束后检查线程是否停在人工审核节点，把待审批内容推给前端
    state = None
    try:
        state = await langgraph_client.threads.get_state(thread_id)
    except Exception as e:  # noqa: BLE001
        _log(f"message_generator: 读取线程状态失败 thread={thread_id}: {e}")

    interrupt_found = False
    if state:
        interrupts = state.get("interrupts") or []
        if state.get("next"):
            for interrupt in interrupts:
                value = interrupt.get("value", {})
                if (
                    isinstance(value, dict)
                    and value.get("type") == "sensitive_tool_approval"
                ):
                    yield (
                        "event: approval\n"
                        f"data: {json.dumps(value, ensure_ascii=False)}\n\n"
                    )
                    interrupt_found = True
                    await _patch_thread_meta(thread_id, pending_approval=True)
                    break

    if not interrupt_found and stream_error is not None:
        friendly, retryable = _friendly_error(stream_error)
        payload = {
            "message": friendly,
            "detail": f"{type(stream_error).__name__}: {stream_error}"[:400],
            "retryable": retryable,
        }
        yield f"event: apperror\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    try:
        yield "event: close\ndata:\n\n"
    except Exception:
        pass


@app.get("/conversations/{thread_id}/final-message")  # type: ignore[misc]
async def final_message(thread_id: str, request: Request, run_id: str):
    """Return the final assistant answer for a run, waiting for it to finish.

    This lets the frontend recover the full answer if the SSE stream was
    interrupted or the browser missed part of it.
    """
    if not await _owns_thread(request, thread_id):
        return _unauthorized()
    try:
        await langgraph_client.runs.join(thread_id, run_id)
    except Exception:
        pass

    content = ""
    reasoning = ""
    try:
        state = await langgraph_client.threads.get_state(thread_id)
        values = state.get("values")
        if isinstance(values, list):
            values = values[-1] if values else {}
        messages = (values or {}).get("messages") or []
        for msg in reversed(messages):
            if not isinstance(msg, dict) or msg.get("type") != "ai":
                continue
            reasoning_parts, text_parts = _extract_content_parts(msg.get("content"))
            if text_parts:
                content = "\n".join(text_parts)
                reasoning = "\n".join(reasoning_parts)
                break
    except Exception:
        pass
    return {"content": content, "reasoning": reasoning}


@app.post("/conversations/{thread_id}/approve")  # type: ignore[misc]
async def approve_tool_call(thread_id: str, request: Request):
    """Resume an interrupted run with the user's approve/reject decision."""
    # 登录 + 归属校验：仅允许会话属主做审批决策（与 delete/meta 路由同口径）
    if not await _owns_thread(request, thread_id):
        return _unauthorized()

    data = await request.json()
    decision = data.get("decision")
    if decision not in ("approve", "reject"):
        return JSONResponse({"error": "invalid decision"}, status_code=400)

    resumed = await langgraph_client.runs.create(
        thread_id=thread_id,
        assistant_id="agent",
        command={"resume": decision},
        stream_mode="messages-tuple",
    )
    # 已由用户决策，清除「待审批」标记（下次若再 interrupt 会重新置位）
    await _patch_thread_meta(thread_id, pending_approval=False)
    return {"run_id": resumed["run_id"]}


@app.post("/conversations/{thread_id}/cancel")  # type: ignore[misc]
async def cancel_run(thread_id: str, request: Request):
    """Cancel the currently running run and stop generating a response."""
    if await require_user(request) is None:
        return _unauthorized()
    data = await request.json()
    run_id = data.get("run_id")
    if not run_id:
        return JSONResponse({"error": "missing run_id"}, status_code=400)

    try:
        await langgraph_client.runs.cancel(thread_id, run_id)
        return {"status": "cancelled"}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/conversations/{thread_id}/feedback")  # type: ignore[misc]
async def conversation_feedback(thread_id: str, request: Request):
    """记录用户对某条回答的 👍/👎 反馈，用于后续质量分析与调优。"""
    if not await _owns_thread(request, thread_id):
        return _unauthorized()
    try:
        data = await request.json()
    except Exception:  # noqa: BLE001
        return JSONResponse({"error": "invalid body"}, status_code=400)
    rating = data.get("rating")
    if rating not in ("up", "down"):
        return JSONResponse({"error": "invalid rating"}, status_code=400)
    idx = str(data.get("idx", ""))[:40]
    await run_in_threadpool(
        db.insert,
        "message_feedback",
        user_id=get_user_id(request),
        thread_id=thread_id,
        message_idx=idx,
        rating=rating,
        created_at=db._now(),
    )
    return {"ok": True}


# Route to stream assistant responses via SSE
@app.get("/conversations/{thread_id}/get-message")  # type: ignore[misc]
async def get_message(thread_id: str, request: Request, run_id: str):
    """SSE endpoint for streaming assistant responses.

    Sets up proper headers for SSE streaming.
    """
    if not await _owns_thread(request, thread_id):
        return _unauthorized()
    return StreamingResponse(
        message_generator(thread_id, run_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


# ==========================================================================
# 业务页面：登录/注册、知识库、简历、职位、指标看板、面试工作台
# —— 全部复用现有玻璃拟态 token 与 ConversationList 侧栏；删除走自定义模态；
#    SSE / HTMX / 审批 / 限流 / 防重入等聊天逻辑不在此处，未做任何改动。
# ==========================================================================

_CATEGORY_LABELS = {"resume": "简历", "jd": "职位", "knowledge": "知识"}


def _fmt_dt(iso: str) -> str:
    """ISO8601 → 本地可读时间（YYYY-MM-DD HH:MM）。失败原样返回。"""
    try:
        dt = datetime.fromisoformat(str(iso).replace("Z", "+00:00")).astimezone()
        return dt.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return (iso or "")[:16]


def _chat_prefill_link(text: str, autosend: bool = False, chain: str | None = None) -> str:
    """生成「新会话 + 预填消息」链接。conversation 路由自动建线程；
    prefill_script 读 ?prefill= 填输入框，autosend=True 时填入后自动点发送，
    让业务页的「下一步」按钮点一下就真正执行，不用再回对话框点一次。
    chain=下一条指令：本条请求成功后自动接着发，用来串起「出题 → 逐题面试」。"""
    params = {"prefill": text}
    if autosend:
        params["autosend"] = "1"
    if chain:
        params["chain"] = chain
    return f"/conversations/{uuid.uuid4()}?" + urlencode(params)


def _del_btn(label: str, url: str, confirm_msg: str, title: str = "删除？") -> Button:
    """删除按钮：复用自定义玻璃模态 agentConfirm（禁用原生 confirm）。"""
    return Button(
        label,
        type="button",
        cls="agent-mini-btn",
        onclick=(
            "agentConfirm("
            + json.dumps(confirm_msg, ensure_ascii=False)
            + ", function(){ fetch("
            + json.dumps(url)
            + ",{method:'DELETE'}).then(function(r){ if(r.ok){location.reload();}"
            " else { window.agentToast('删除失败', true); } })"
            ".catch(function(){ window.agentToast('删除失败', true); }); }, "
            + json.dumps(title, ensure_ascii=False)
            + ")"
        ),
    )


def _biz_header(title: str, sub: str) -> Div:
    """业务页顶部玻璃 header：复用 .agent-header；含移动菜单按钮、主题切换、返回对话。"""
    return Div(
        Div(
            Button(
                "☰",
                type="button",
                title="打开侧边栏",
                aria_label="打开侧边栏",
                onclick="document.getElementById('sidebar').classList.toggle('open');",
                cls="agent-iconbtn agent-menu-btn",
            ),
            Div(
                Div(title, cls="hc-title"),
                Div(sub, cls="hc-sub"),
                cls="tt",
            ),
            cls="agent-header-left",
        ),
        Div(
            A("💬 对话", href="/", cls="agent-mini-btn", style="display:grid;place-items:center;text-decoration:none;"),
            Button(
                "◐",
                type="button",
                title="切换深浅色",
                aria_label="切换深浅色",
                onclick="window.agentToggleTheme()",
                cls="agent-iconbtn",
            ),
            cls="agent-acts",
        ),
        cls="agent-header",
    )


def _flow_bar(page_key: str) -> Div:
    """业务页顶部全流程导航：简历 → JD → 匹配 → 面试 → 报告，当前步骤高亮。
    后两步没有独立页面，用自动发送的聊天链接直达。"""
    steps = [
        ("resumes", "① 简历", "/resumes"),
        ("jobs", "② JD", "/jobs"),
        ("match", "③ 匹配分析", _chat_prefill_link("基于我已确认的职位和简历，做一次匹配分析。", autosend=True)),
        ("interviews", "④ 模拟面试", "/interviews"),
        ("report", "⑤ 评估报告", _chat_prefill_link("生成面试报告", autosend=True)),
    ]
    nodes = [
        A(label, href=href, cls="flow-step" + (" is-active" if key == page_key else ""))
        for key, label, href in steps
    ]
    return Div(
        Span("面试全流程", cls="flow-hd"),
        Div(*nodes, cls="flow-steps"),
        cls="flow-bar glass-soft",
    )


async def _biz_shell(request: Request, user: dict, page_key: str, title: str, sub: str, body_children: list):
    """业务页统一外壳：blobs + 侧栏（复用 ConversationList）+ 玻璃 header + 可滚动主体。"""
    user_id = str(user["id"])
    main = Div(
        _biz_header(title, sub),
        Div(_flow_bar(page_key), *body_children, cls="biz-scroll"),
        cls="agent-main",
    )
    page = Div(
        Div(Span(cls="b1"), Span(cls="b2"), Span(cls="b3"), cls="agent-blobs"),
        Div(
            await ConversationList(user_id, "", username=user.get("username", ""), page=page_key),
            Div("", id="sidebar-resizer", cls="agent-resizer"),
            main,
            cls="agent-body",
        ),
        cls="agent-root",
    )
    return (Title(f"Agent Console · {title}"), page)


def _banner(request: Request) -> list:
    """把 ?msg= / ?err= 查询参数回显成页面提示条（重定向后一次性提示）。"""
    msg = request.query_params.get("msg")
    err = request.query_params.get("err")
    out = []
    if err:
        out.append(Div(err, cls="biz-banner err"))
    elif msg:
        out.append(Div(msg, cls="biz-banner"))
    return out


def _empty(text: str) -> Div:
    return Div(text, cls="biz-empty")


# ----------------------------- B. 登录 / 注册 / 退出 -----------------------------

def _auth_shell(card: Div):
    """登录/注册独立玻璃卡片页（无侧栏）。"""
    return Div(
        Div(Span(cls="b1"), Span(cls="b2"), Span(cls="b3"), cls="agent-blobs"),
        Div(
            Div(
                Div(
                    Div("⌬", cls="agent-orb hero"),
                    card,
                    cls="login-card glass",
                ),
                cls="login-center",
            ),
            cls="agent-main",
        ),
        cls="agent-root",
    )


def _login_page(error: str | None = None) -> tuple:
    card = Div(
        Div("欢迎回来", cls="login-title"),
        Div("登录以管理你的简历、职位与面试", cls="login-sub"),
        # 用 * 解包：直接传 list 会被 FastHTML 渲染成文本 "[]"，正是截图里那个乱码
        *( [Div(error, cls="login-err")] if error else [] ),
        Form(
            Label("用户名", Input(name="username", type="text", autocomplete="username", cls="biz-input", required=True), cls="biz-field"),
            Label("密码", Input(name="password", type="password", autocomplete="current-password", cls="biz-input", required=True), cls="biz-field"),
            Button("登 录", type="submit", cls="login-btn"),
            action="/login",
            method="post",
            cls="biz-form",
        ),
        Div(
            A("没有账号？立即注册", href="/register", onclick="location.href='/register';return false;", cls="login-link-primary"),
            Button("← 返回对话", type="button", cls="login-link-ghost",
                   onclick="if(window.agentToast)window.agentToast('当前未登录，请先登录或注册');"),
            cls="login-foot",
        ),
    )
    return (Title("登录 · Agent Console"), _auth_shell(card))


def _register_page(error: str | None = None) -> tuple:
    card = Div(
        Div("创建账号", cls="login-title"),
        Div("注册后自动登录，开始你的求职准备", cls="login-sub"),
        *( [Div(error, cls="login-err")] if error else [] ),
        Form(
            Label("用户名", Input(name="username", type="text", autocomplete="username", cls="biz-input", required=True), cls="biz-field"),
            Label("密码（至少 6 位）", Input(name="password", type="password", autocomplete="new-password", cls="biz-input", required=True), cls="biz-field"),
            Button("注 册", type="submit", cls="login-btn"),
            action="/register",
            method="post",
            cls="biz-form",
        ),
        Div(
            A("已有账号？登录", href="/login", onclick="location.href='/login';return false;", cls="login-link-primary"),
            Button("← 返回对话", type="button", cls="login-link-ghost",
                   onclick="if(window.agentToast)window.agentToast('当前未登录，请先登录或注册');"),
            cls="login-foot",
        ),
    )
    return (Title("注册 · Agent Console"), _auth_shell(card))


@app.get("/login")  # type: ignore[misc]
async def login_form(request: Request):
    if await require_user(request) is not None:
        return RedirectResponse("/", status_code=302)
    return _login_page()


@app.get("/register")  # type: ignore[misc]
async def register_form(request: Request):
    if await require_user(request) is not None:
        return RedirectResponse("/", status_code=302)
    return _register_page()


@app.post("/login")  # type: ignore[misc]
async def login_submit(request: Request):
    form = await request.form()
    username = form.get("username", "")
    password = form.get("password", "")
    ok, msg, user_id = await run_in_threadpool(auth.login_user, username, password)
    if not ok:
        return _login_page(msg)
    response = RedirectResponse("/", status_code=302)
    token = await run_in_threadpool(auth.make_token, str(user_id))
    response.set_cookie(
        key="session", value=token,
        httponly=True, max_age=86400 * 7, samesite="lax",
        secure=os.getenv("SESSION_COOKIE_SECURE", "") == "1",
    )
    # 兼容旧逻辑：同时把业务 user_id 落到 user_id cookie（graph/db 以 session 为准）
    response.set_cookie(key="user_id", value=str(user_id), httponly=True)
    return response


@app.post("/register")  # type: ignore[misc]
async def register_submit(request: Request):
    form = await request.form()
    username = form.get("username", "")
    password = form.get("password", "")
    ok, msg = await run_in_threadpool(auth.register_user, username, password)
    if not ok:
        return _register_page(msg)
    # msg 成功时为 user_id 字符串 → 自动登录
    response = RedirectResponse("/", status_code=302)
    token = await run_in_threadpool(auth.make_token, str(msg))
    response.set_cookie(
        key="session", value=token,
        httponly=True, max_age=86400 * 7, samesite="lax",
        secure=os.getenv("SESSION_COOKIE_SECURE", "") == "1",
    )
    response.set_cookie(key="user_id", value=str(msg), httponly=True)
    return response


@app.get("/logout")  # type: ignore[misc]
async def logout(request: Request):
    # 服务端撤销：bump token_epoch，使此前签发的所有会话 token 失效（不依赖删 cookie）
    uid = get_user_id(request)
    if uid:
        await run_in_threadpool(db.bump_token_epoch, uid)
    response = RedirectResponse("/login", status_code=302)
    response.delete_cookie("session")
    response.delete_cookie("user_id")
    return response


# ----------------------------- C. 知识库管理 -----------------------------

@app.get("/kb")  # type: ignore[misc]
async def kb_page(request: Request):
    user, user_id = await _guard_page(request)
    if user is None:
        return RedirectResponse("/login", status_code=302)
    docs = await run_in_threadpool(db.list_kb_docs, user_id)

    def _doc_card(row) -> Div:
        cat = row["category"] or "knowledge"
        label = _CATEGORY_LABELS.get(cat, cat)
        doc_id = row["doc_id"]
        return Div(
            Div(
                Span(label, cls=f"badge {cat}"),
                Span(row["source"] or doc_id, cls="biz-card-title"),
                cls="biz-card-head",
            ),
            Div(
                Span(f"doc_id · {doc_id}", cls="mono"),
                cls="biz-meta",
            ),
            Div(f"入库时间 · {_fmt_dt(row['created_at'])}", cls="biz-meta"),
            Div(
                _del_btn("🗑 删除", f"/kb/{doc_id}", "该文档及其向量索引将被永久删除，确定继续吗？", "删除文档？"),
                cls="biz-actions",
            ),
            cls="biz-card glass-soft",
        )

    body = [
        *_banner(request),
        Div(
            H3("上传文档到知识库", style="margin:0 0 10px;"),
            Div(
                "ℹ️ 首次上传或检索时，系统需要下载中文向量模型（约 100MB），可能等待 1–3 分钟；"
                "之后会复用本地缓存，速度快很多。",
                cls="biz-note",
            ),
            Form(
                Label(
                    "选择文件（.txt / .md / .pdf）",
                    Input(type="file", name="file", accept=".txt,.md,.markdown,.pdf", required=True),
                    cls="biz-field",
                ),
                Label(
                    "分类",
                    Select(
                        Option("知识库 knowledge", value="knowledge"),
                        Option("简历 resume", value="resume"),
                        Option("职位 jd", value="jd"),
                        name="category",
                        cls="biz-select",
                    ),
                    cls="biz-field",
                ),
                Button("上传并入库", type="submit", cls="biz-submit"),
                action="/kb/upload",
                method="post",
                enctype="multipart/form-data",
                # 提交后进入阻塞解析/向量化：即时给出进度反馈并禁用按钮，避免用户重复点击或误以为卡死
                onsubmit=(
                    "var b=this.querySelector('button[type=submit]');"
                    "if(b){b.disabled=true;b.textContent='正在解析并向量化…';}"
                    "var n=document.getElementById('kb-upload-hint');if(n){n.style.display='block';}"
                ),
                cls="biz-form",
            ),
            Div("上传后按内容哈希去重；重复内容将被跳过。", cls="biz-note"),
            Div(
                "⏳ 正在解析文档并写入向量库，请勿关闭或刷新页面…",
                id="kb-upload-hint",
                cls="biz-banner",
                style="display:none;margin-top:8px;",
            ),
            cls="biz-card glass",
        ),
        Div(
            H3("检索测试（命中预览）", style="margin:0 0 8px;"),
            Form(
                Input(
                    type="search",
                    name="q",
                    placeholder="输入问题，测试知识库能否检索到…",
                    required=True,
                    style="flex:1;min-width:220px;padding:9px 12px;border-radius:12px;"
                          "border:1px solid var(--glass-brd-soft);background:var(--glass-2);color:var(--text-1);",
                ),
                Button("🔎 检索测试", type="submit", cls="biz-submit"),
                action="/kb/search",
                method="get",
                style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;",
            ),
            Div("用于验证上传内容能否被检索到（Top-5，返回来源与相关度）。", cls="biz-note"),
            cls="biz-card glass",
        ),
        H3(f"文档列表（{len(docs)}）", style="margin:6px 0 0;"),
    ]
    if docs:
        body.append(Div(*[_doc_card(r) for r in docs], cls="biz-grid"))
    else:
        body.append(_empty("还没有文档，先在上方上传，或去对话里保存简历 / 解析 JD。"))

    return await _biz_shell(request, user, "kb", "知识库", "文档 · 向量检索 · 分类管理", body)


@app.get("/kb/search")  # type: ignore[misc]
async def kb_search(request: Request):
    """知识库检索测试：验证上传内容是否可被检索，返回 Top-5 及来源/相关度。"""
    user, user_id = await _guard_page(request)
    if user is None:
        return RedirectResponse("/login", status_code=302)
    q = (request.query_params.get("q") or "").strip()
    body = [
        *_banner(request),
        Div(
            A("← 返回知识库", href="/kb", cls="agent-mini-btn", style="text-decoration:none;"),
            cls="biz-actions",
        ),
    ]
    if not q:
        body.append(_empty("请输入要检索的问题。"))
    else:
        try:
            hits = await run_in_threadpool(rag.search, user_id, q, 5)
        except Exception as e:  # noqa: BLE001
            _log(f"kb_search: 检索失败 user={user_id}: {e}")
            hits = []
        if hits:
            for h in hits:
                src = h.get("source") or h.get("doc_id") or "未知来源"
                section = f"（{h['section']}）" if h.get("section") else ""
                body.append(
                    Div(
                        Div(f"{src}{section} · 相关度 {h.get('score', 0):.2f}", cls="biz-card-title"),
                        Div(
                            (h.get("text") or "")[:600],
                            cls="biz-meta",
                            style="white-space:pre-wrap;",
                        ),
                        cls="biz-card glass-soft",
                    )
                )
        else:
            body.append(_empty("没有检索到相关内容，可检查文档是否已上传、分类是否正确。"))
    return await _biz_shell(request, user, "kb", "知识库检索", f"query · {q or '（空）'}", body)


@app.post("/kb/upload")  # type: ignore[misc]
async def kb_upload(request: Request):
    if await require_user(request) is None:
        return _unauthorized()
    user_id = get_user_id(request)
    form = await request.form()
    upload = form.get("file")
    category = (form.get("category") or "knowledge")
    if category not in _CATEGORY_LABELS:
        category = "knowledge"
    if upload is None or not hasattr(upload, "read"):
        return RedirectResponse("/kb?err=" + urlencode({"err": "未选择文件"}), status_code=302)

    data = await upload.read()
    filename = getattr(upload, "filename", "") or "uploaded.txt"
    if not data:
        return RedirectResponse("/kb?err=" + urlencode({"err": "文件为空"}), status_code=302)

    h = rag.file_hash(data)
    dup = await run_in_threadpool(
        db.fetch_one,
        "SELECT doc_id FROM kb_docs WHERE user_id = ? AND file_hash = ? LIMIT 1",
        (user_id, h),
    )
    if dup is not None:
        return RedirectResponse(
            "/kb?msg=" + urlencode({"msg": f"已存在内容相同的文档（{dup['doc_id']}），本次跳过入库"}),
            status_code=302,
        )

    doc_id = "kb-" + uuid.uuid4().hex[:12]
    # 解析 + 向量化（重依赖失败时仍登记索引行，保证列表可见、可删除）
    warn = ""

    def _ingest():
        text = rag.parse_document(data, filename)
        rag.ingest_text(user_id, doc_id, category, filename, text)

    try:
        await run_in_threadpool(_ingest)
    except Exception as e:  # noqa: BLE001
        warn = "（已向量化失败，仅登记索引：" + str(e)[:80] + "）"

    await run_in_threadpool(
        db.insert,
        "kb_docs",
        user_id=user_id, doc_id=doc_id, category=category,
        source=filename, file_hash=h, created_at=db._now(),
    )
    msg = f"已上传并入库：{filename}{warn}"
    return RedirectResponse("/kb?msg=" + urlencode({"msg": msg}), status_code=302)


@app.delete("/kb/{doc_id}")  # type: ignore[misc]
async def kb_delete(doc_id: str, request: Request):
    if await require_user(request) is None:
        return _unauthorized()
    user_id = get_user_id(request)
    row = await run_in_threadpool(db.get_kb_doc, user_id, doc_id)
    if row is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    try:
        await run_in_threadpool(rag.delete_by_doc, user_id, doc_id)
    except Exception:  # noqa: BLE001 - 向量删除失败不阻塞索引删除
        pass
    await run_in_threadpool(db.delete_kb_doc, user_id, doc_id)
    return JSONResponse({"ok": True})


# ----------------------------- D. 简历管理 -----------------------------

@app.get("/resumes")  # type: ignore[misc]
async def resumes_page(request: Request):
    user, user_id = await _guard_page(request)
    if user is None:
        return RedirectResponse("/login", status_code=302)
    resumes = await run_in_threadpool(db.list_resumes, user_id)

    def _resume_card(row) -> Div:
        rid = row["id"]
        preview = " ".join((row["raw_text"] or "").split())[:80]
        return Div(
            Div(
                Span("简历", cls="badge resume"),
                Span(row["title"] or f"简历 {rid}", cls="biz-card-title"),
                cls="biz-card-head",
            ),
            Div(preview or "（空）", cls="biz-meta", style="min-height:2.4em;"),
            Div(f"ID · {rid} · {_fmt_dt(row['created_at'])}", cls="biz-meta"),
            Div(
                A("查看原文", href=f"/resumes/{rid}", cls="agent-mini-btn", style="text-decoration:none;"),
                _del_btn("🗑 删除", f"/resumes/{rid}", "该简历及其向量索引将被永久删除，确定继续吗？", "删除简历？"),
                cls="biz-actions",
            ),
            cls="biz-card glass-soft",
        )

    body = [
        *_banner(request),
        Div(
            H3("新增简历（粘贴文本）", style="margin:0 0 10px;"),
            Form(
                Label("标题", Input(name="title", type="text", placeholder="如：后端工程师-张三", cls="biz-input"), cls="biz-field"),
                Label("简历全文", Textarea(name="text", cls="biz-textarea", placeholder="粘贴简历纯文本…", required=True), cls="biz-field"),
                Button("保存并入库", type="submit", cls="biz-submit"),
                action="/resumes",
                method="post",
                cls="biz-form",
                # 首次上传要加载 BGE 向量模型（可能十几秒），给出明确反馈，避免像卡死
                onsubmit=(
                    "var b=this.querySelector('button[type=submit]');"
                    "if(b){b.disabled=true;b.textContent='正在向量化入库，请稍候…';}"
                ),
            ),
            Div("保存后会写入 resumes 表，并以 category=resume 向量化进知识库。", cls="biz-note"),
            cls="biz-card glass",
        ),
        H3(f"简历列表（{len(resumes)}）", style="margin:6px 0 0;"),
    ]
    if resumes:
        body.append(Div(*[_resume_card(r) for r in resumes], cls="biz-grid"))
    else:
        body.append(_empty("还没有简历，粘贴一份，或去对话里让助手帮你保存。"))

    return await _biz_shell(request, user, "resumes", "简历", "简历库 · 匹配分析的基础", body)


@app.get("/resumes/{rid}")  # type: ignore[misc]
async def resume_detail(rid: int, request: Request):
    user, user_id = await _guard_page(request)
    if user is None:
        return RedirectResponse("/login", status_code=302)
    row = await run_in_threadpool(db.get_resume, user_id, rid)
    if row is None:
        return RedirectResponse("/resumes?err=" + urlencode({"err": "未找到该简历"}), status_code=302)
    body = [
        Div(
            Div(
                Span("简历", cls="badge resume"),
                Span(row["title"] or f"简历 {rid}", cls="biz-card-title"),
                cls="biz-card-head",
            ),
            Div(row["raw_text"] or "（空）", cls="markdown-content", style="white-space:pre-wrap;font-size:.84rem;line-height:1.6;"),
            Div(
                A("← 返回列表", href="/resumes", cls="agent-mini-btn", style="text-decoration:none;"),
                _del_btn("🗑 删除", f"/resumes/{rid}", "该简历及其向量索引将被永久删除，确定继续吗？", "删除简历？"),
                cls="biz-actions",
            ),
            cls="biz-card glass",
        ),
    ]
    return await _biz_shell(request, user, "resumes", "简历详情", f"ID · {rid}", body)


@app.post("/resumes")  # type: ignore[misc]
async def resume_create(request: Request):
    if await require_user(request) is None:
        return _unauthorized()
    user_id = get_user_id(request)
    form = await request.form()
    title = (form.get("title") or "未命名简历").strip() or "未命名简历"
    text = form.get("text") or ""
    if not text.strip():
        return RedirectResponse("/resumes?err=" + urlencode({"err": "简历正文不能为空"}), status_code=302)

    rid = await run_in_threadpool(
        db.insert, "resumes", user_id=user_id, title=title, raw_text=text, created_at=db._now()
    )
    doc_id = f"resume-{rid}"
    warn = ""
    try:
        chunks = await run_in_threadpool(rag.ingest_text, user_id, doc_id, "resume", title, text)
    except Exception as e:  # noqa: BLE001
        chunks = 0
        warn = "（向量化失败，仅存原文：" + str(e)[:80] + "）"
    await run_in_threadpool(
        db.insert,
        "kb_docs", user_id=user_id, doc_id=doc_id, category="resume",
        source=title, created_at=db._now(),
    )
    msg = f"简历已保存（ID {rid}，向量化 {chunks} 块）{warn}"
    return RedirectResponse("/resumes?msg=" + urlencode({"msg": msg}), status_code=302)


@app.delete("/resumes/{rid}")  # type: ignore[misc]
async def resume_delete(rid: int, request: Request):
    if await require_user(request) is None:
        return _unauthorized()
    user_id = get_user_id(request)
    row = await run_in_threadpool(db.get_resume, user_id, rid)
    if row is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    doc_id = f"resume-{rid}"
    try:
        await run_in_threadpool(rag.delete_by_doc, user_id, doc_id)
    except Exception:  # noqa: BLE001
        pass
    await run_in_threadpool(db.delete_kb_doc, user_id, doc_id)
    await run_in_threadpool(db.delete, "resumes", rid, user_id)
    return JSONResponse({"ok": True})


# ----------------------------- E. 职位 / JD 管理 -----------------------------

@app.get("/jobs")  # type: ignore[misc]
async def jobs_page(request: Request):
    user, user_id = await _guard_page(request)
    if user is None:
        return RedirectResponse("/login", status_code=302)
    jobs = await run_in_threadpool(db.list_jobs, user_id)
    paste_thread = str(uuid.uuid4())

    def _job_card(row) -> Div:
        jid = row["id"]
        confirmed = bool(row["confirmed"])
        badge = Span("已确认", cls="badge ok") if confirmed else Span("待确认", cls="badge warn")
        title = f"{row['company'] or '未知公司'} · {row['title'] or '未知职位'}"
        actions = []
        if not confirmed:
            actions.append(
                Button(
                    "✓ 确认入库",
                    type="button",
                    cls="agent-mini-btn",
                    onclick=(
                        "fetch('/jobs/" + str(jid) + "/confirm',{method:'POST'})"
                        ".then(function(r){ if(r.ok){location.reload();} else {window.agentToast('确认失败',true);} })"
                        ".catch(function(){ window.agentToast('确认失败', true); });"
                    ),
                )
            )
            actions.append(Div("⚠ 确认入库后，才能做匹配分析 / 生成面试题", cls="biz-note"))
        else:
            # 已确认：直接给出“下一步”入口，免去用户记口令（携带 job_id 让工作员定位职位）
            actions.append(
                A(
                    "🎯 匹配分析",
                    href=_chat_prefill_link(f"基于 job_id={jid} 的职位和我的简历，做一次匹配分析。", autosend=True),
                    cls="agent-mini-btn",
                    style="text-decoration:none;",
                )
            )
            actions.append(
                A(
                    "📝 生成面试题",
                    href=_chat_prefill_link(f"基于 job_id={jid} 的职位和我的简历，生成面试预测题。", autosend=True),
                    cls="agent-mini-btn",
                    style="text-decoration:none;",
                )
            )
            # 一步到位：直接进逐题面试，不用先手动发"开始模拟面试"
            actions.append(
                A(
                    "🎤 一键出题 + 逐题面试",
                    href=_chat_prefill_link(
                        f"基于 job_id={jid} 的职位和我的简历，生成面试预测题。",
                        autosend=True,
                        chain="开始模拟面试",
                    ),
                    cls="agent-mini-btn agent-mini-btn-primary",
                    style="text-decoration:none;",
                )
            )
        actions.append(
            _del_btn("🗑 删除", f"/jobs/{jid}", "该职位及其向量索引将被永久删除，确定继续吗？", "删除职位？")
        )
        return Div(
            Div(
                badge,
                Span(title, cls="biz-card-title"),
                cls="biz-card-head",
            ),
            Div(f"ID · {jid} · {_fmt_dt(row['created_at'])}", cls="biz-meta"),
            Details(
                Summary("JD 原文 / 解析结果"),
                Div((row["raw_text"] or "（无原文）")[:2000], cls="biz-meta", style="white-space:pre-wrap;margin-top:8px;"),
                Div("解析：" + (row["parsed_json"] or "（无）")[:1500], cls="mono", style="margin-top:6px;white-space:pre-wrap;word-break:break-all;color:var(--text-2);"),
            ),
            Div(*actions, cls="biz-actions"),
            cls="biz-card glass-soft",
        )

    body = [
        *_banner(request),
        Div(
            H3("导入新 JD（粘贴原文 → 去对话解析）", style="margin:0 0 10px;"),
            Label(
                "JD 原文",
                Textarea(
                    id="jd-paste",
                    cls="biz-textarea",
                    placeholder="粘贴职位描述原文…",
                ),
                cls="biz-field",
            ),
            Button(
                "💬 去对话解析入库",
                type="button",
                cls="biz-submit",
                onclick=(
                    "var t=document.getElementById('jd-paste').value||'';"
                    "if(!t.trim()){window.agentToast('请先粘贴 JD 原文',true);return;}"
                    "var m='请帮我解析以下 JD 并入库：\\n\\n'+t;"
                    "location.href='/conversations/" + paste_thread + "?prefill='+encodeURIComponent(m)+'&autosend=1';"
                ),
            ),
            Div("解析由 jd_parser 工作员完成，结果以「待确认」状态入库，回到本页确认。", cls="biz-note"),
            cls="biz-card glass",
        ),
        H3(f"职位列表（{len(jobs)}）", style="margin:6px 0 0;"),
    ]
    if jobs:
        body.append(Div(*[_job_card(r) for r in jobs], cls="biz-grid"))
    else:
        body.append(_empty("还没有职位，粘贴 JD 去对话解析，或等待助手帮你入库。"))

    return await _biz_shell(request, user, "jobs", "职位 / JD", "职位描述 · 解析确认 · 匹配基础", body)


@app.post("/jobs/{jid}/confirm")  # type: ignore[misc]
async def job_confirm(jid: int, request: Request):
    if await require_user(request) is None:
        return _unauthorized()
    user_id = get_user_id(request)
    row = await run_in_threadpool(db.get_job, user_id, jid)
    if row is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    await run_in_threadpool(db.update, "jobs", jid, user_id=user_id, confirmed=1)
    return JSONResponse({"ok": True})


@app.delete("/jobs/{jid}")  # type: ignore[misc]
async def job_delete(jid: int, request: Request):
    if await require_user(request) is None:
        return _unauthorized()
    user_id = get_user_id(request)
    row = await run_in_threadpool(db.get_job, user_id, jid)
    if row is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    doc_id = f"job-{jid}"
    try:
        await run_in_threadpool(rag.delete_by_doc, user_id, doc_id)
    except Exception:  # noqa: BLE001
        pass
    await run_in_threadpool(db.delete_kb_doc, user_id, doc_id)
    await run_in_threadpool(db.delete, "jobs", jid, user_id)
    return JSONResponse({"ok": True})


# ----------------------------- F. 指标看板 -----------------------------

def _stat_card(num: str, label: str) -> Div:
    return Div(
        Div(num, cls="stat-num"),
        Div(label, cls="stat-label"),
        cls="biz-card glass",
    )


@app.get("/dashboard")  # type: ignore[misc]
async def dashboard_page(request: Request):
    user, user_id = await _guard_page(request)
    if user is None:
        return RedirectResponse("/login", status_code=302)
    stats = await run_in_threadpool(db.dashboard_stats, user_id)
    recent = await run_in_threadpool(
        db.fetch_all,
        "SELECT * FROM run_logs WHERE user_id = ? ORDER BY id DESC LIMIT 20", (user_id,)
    )

    def _pct(x: float) -> str:
        return f"{x * 100:.1f}%"

    def _ms(x) -> str:
        try:
            return f"{float(x):.0f} ms"
        except Exception:
            return "-"

    def _cost(x) -> str:
        try:
            return f"¥{float(x):.4f}"
        except Exception:
            return "-"

    agent_rows = []
    for a in stats["by_agent"]:
        calls = a.get("calls") or 0
        ok_calls = a.get("ok_calls") or 0
        rate = (ok_calls / calls) if calls else 0.0
        agent_rows.append(
            Tr(
                Td(Span(a.get("agent") or "-", cls="mono")),
                Td(str(calls)),
                Td(_pct(rate)),
                Td(_ms(a.get("avg_latency_ms"))),
                Td(_cost(a.get("total_cost"))),
            )
        )
    agent_table = Div(
        H3("按 Agent 分组", style="margin:6px 0 0;"),
        Div(
            Table(
                Thead(Tr(Th("Agent"), Th("次数"), Th("成功率"), Th("平均耗时"), Th("成本"))),
                Tbody(*agent_rows if agent_rows else [Tr(Td("暂无数据", colspan="5", style="color:var(--text-3);"))]),
                cls="biz-table",
            ),
            cls="biz-card glass",
            style="overflow-x:auto;",
        ),
        style="display:flex;flex-direction:column;",
    )

    run_rows = []
    for r in recent:
        status = (r["status"] or "")
        badge_cls = "ok" if status == "ok" else ("warn" if status == "interrupted" else "err")
        run_rows.append(
            Tr(
                Td(_fmt_dt(r["created_at"]), cls="mono"),
                Td(Span(r["agent"] or "-", cls="mono")),
                Td(Span(status or "-", cls=f"badge {badge_cls}")),
                Td(_ms(r["latency_ms"])),
                Td(_cost(r["cost"])),
            )
        )
    run_table = Div(
        H3("最近运行明细（近 20 条）", style="margin:6px 0 0;"),
        Div(
            Table(
                Thead(Tr(Th("时间"), Th("Agent"), Th("状态"), Th("耗时"), Th("成本"))),
                Tbody(*run_rows if run_rows else [Tr(Td("暂无运行记录", colspan="5", style="color:var(--text-3);"))]),
                cls="biz-table",
            ),
            cls="biz-card glass",
            style="overflow-x:auto;",
        ),
        style="display:flex;flex-direction:column;",
    )

    body = [
        *_banner(request),
        Div(
            _stat_card(str(stats["total_runs"]), "总调用"),
            _stat_card(_pct(stats["success_rate"]), "成功率"),
            _stat_card(_ms(stats["avg_latency_ms"]), "平均时延"),
            _stat_card(f"{stats['total_tokens']:,}", "总 Token"),
            _stat_card(_cost(stats["total_cost"]), "总成本"),
            cls="biz-grid",
        ),
        agent_table,
        run_table,
    ]
    return await _biz_shell(request, user, "dashboard", "指标看板", "运行统计 · 成本 · 时延", body)


# ----------------------------- G. 面试工作台 -----------------------------

def _report_to_markdown(data: dict) -> str:
    """把 reports.content_json 结构渲染成 Markdown 文本（供 marked 渲染）。"""
    if not isinstance(data, dict):
        return "（报告内容无法解析）"
    lines = []
    total = data.get("total_score")
    if total is not None:
        lines.append(f"## 总分：{total} / 100\n")
    per = data.get("per_question") or []
    if per:
        lines.append("### 逐题评分\n")
        for i, q in enumerate(per, 1):
            if not isinstance(q, dict):
                continue
            lines.append(f"**{i}. {q.get('question', '')}** — {q.get('score', '-')} 分")
            for key, lab in (("completeness", "完整性"), ("accuracy", "准确性"), ("structure", "表达结构")):
                if q.get(key):
                    lines.append(f"- {lab}：{q[key]}")
            lines.append("")
    for key, head in (("strengths", "优势"), ("improvements", "改进建议"), ("study_plan", "学习建议")):
        items = data.get(key) or []
        if items:
            lines.append(f"### {head}\n")
            for it in items:
                lines.append(f"- {it}")
            lines.append("")
    if len(lines) <= 1:
        return "（报告为空）"
    return "\n".join(lines)


@app.get("/interviews")  # type: ignore[misc]
async def interviews_page(request: Request):
    user, user_id = await _guard_page(request)
    if user is None:
        return RedirectResponse("/login", status_code=302)
    sessions = await run_in_threadpool(db.list_sessions, user_id)
    jobs = await run_in_threadpool(db.list_jobs, user_id)
    confirmed_jobs = [j for j in jobs if j["confirmed"]]

    async def _names(row):
        job = await run_in_threadpool(db.get_job, user_id, row["job_id"]) if row["job_id"] else None
        resume = await run_in_threadpool(db.get_resume, user_id, row["resume_id"]) if row["resume_id"] else None
        return job, resume

    cards = []
    for row in sessions:
        job, resume = await _names(row)
        sid = row["id"]
        status = row["status"] or "active"
        badge = Span("进行中", cls="badge warn") if status == "active" else Span("已结束", cls="badge ok")
        job_name = f"{job['company']}·{job['title']}" if job else "未关联职位"
        resume_name = (resume["title"] if resume and resume["title"] else "简历") if resume else "未关联简历"
        cards.append(Div(
            Div(
                badge,
                Span(f"面试会话 #{sid}", cls="biz-card-title"),
                cls="biz-card-head",
            ),
            Div(f"职位：{job_name}", cls="biz-meta"),
            Div(f"简历：{resume_name}", cls="biz-meta"),
            Div(f"开始 · {_fmt_dt(row['started_at'])}", cls="biz-meta"),
            Div(
                A("查看记录 →", href=f"/interviews/{sid}", cls="agent-mini-btn", style="text-decoration:none;"),
                *(
                    [
                        A("▶ 继续面试", href=_chat_prefill_link(f"继续模拟面试，session_id={sid}", autosend=True),
                          cls="agent-mini-btn", style="text-decoration:none;"),
                        A("📊 生成评估报告", href=_chat_prefill_link(f"为 session_id={sid} 的面试生成评估报告", autosend=True),
                          cls="agent-mini-btn", style="text-decoration:none;"),
                    ]
                    if status == "active"
                    else []
                ),
                cls="biz-actions",
            ),
            cls="biz-card glass-soft",
        ))

    # 有已确认职位时直接给出一键入口：点一下就进逐题面试，不再手工发口令
    guide_actions = []
    for j in confirmed_jobs[:3]:
        jname = f"{j['company'] or '未知公司'}·{j['title'] or '职位'}"
        guide_actions.append(
            A(
                f"🎤 用「{jname}」一键出题 + 逐题面试",
                href=_chat_prefill_link(
                    f"基于 job_id={j['id']} 的职位和我的简历，生成面试预测题。",
                    autosend=True,
                    chain="开始模拟面试，逐题提问，每道题等我作答后再出下一题。",
                ),
                cls="biz-submit",
                style="text-decoration:none;display:inline-block;margin-right:10px;",
            )
        )
    if not guide_actions:
        guide_actions.append(
            A(
                "🎤 去对话开始",
                href=_chat_prefill_link(
                    "我想开始一轮模拟面试。请先确认我已解析并确认的 JD，"
                    "然后按「匹配分析 → 出题 → 模拟面试 → 评估报告」的流程引导我。",
                    autosend=True,
                ),
                cls="biz-submit",
                style="text-decoration:none;display:inline-block;",
            )
        )

    guide = Div(
        H3("开始新模拟面试", style="margin:0 0 8px;"),
        Div(
            "业务动线：解析 JD → 确认入库 → 匹配分析 → 生成面试题 → 模拟面试 → 生成评估报告。"
            + ("当前已有已确认职位，点下面按钮直接进入逐题面试。" if confirmed_jobs else "请先到「职位 / JD」页确认一份 JD。"),
            cls="biz-note",
            style="margin-bottom:12px;",
        ),
        Div(*guide_actions, style="display:flex;flex-wrap:wrap;gap:8px;"),
        cls="biz-card glass",
    )

    body = [
        *_banner(request),
        guide,
        H3(f"面试会话（{len(sessions)}）", style="margin:6px 0 0;"),
    ]
    if sessions:
        body.append(Div(*cards, cls="biz-grid"))
    else:
        body.append(_empty("还没有面试会话，先在对话里解析 JD 并出题，即可开始模拟面试。"))

    return await _biz_shell(request, user, "interviews", "面试工作台", "模拟面试 · 问答记录 · 评估报告", body)


@app.get("/interviews/{sid}")  # type: ignore[misc]
async def interview_detail(sid: int, request: Request):
    user, user_id = await _guard_page(request)
    if user is None:
        return RedirectResponse("/login", status_code=302)
    session = await run_in_threadpool(db.get_session, user_id, sid)
    if session is None:
        return RedirectResponse("/interviews?err=" + urlencode({"err": "未找到该面试会话"}), status_code=302)

    msgs = await run_in_threadpool(db.list_session_messages, user_id, sid)
    questions = await run_in_threadpool(db.list_questions, user_id, sid)
    answered = len([m for m in msgs if (m["role"] or "") == "user"])
    bubbles = []
    for i, m in enumerate(msgs):
        mtype = "human" if m["role"] == "user" else "ai"
        bubbles.append(ChatMessage({"type": mtype, "content": m["content"] or ""}, f"iv-{sid}-{i}"))

    transcript = (
        Div(*bubbles, cls="agent-chat")
        if bubbles
        else _empty("该会话还没有问答记录。")
    )

    report_block = None
    if (session["status"] or "") == "finished":
        all_reports = await run_in_threadpool(db.list_reports, user_id)
        reports = [r for r in all_reports if r["session_id"] == sid]
        if reports:
            rep = reports[0]
            try:
                data = json.loads(rep["content_json"] or "{}")
            except Exception:
                data = {"raw": rep["content_json"] or ""}
            md = _report_to_markdown(data)
            score = rep["total_score"]
            report_block = Div(
                Div(
                    Span("评估报告", cls="badge ok"),
                    Span(f"总分 {score if score is not None else '-'}", cls="biz-card-title"),
                    cls="biz-card-head",
                ),
                Div(md, cls="markdown-content"),
                cls="biz-card glass",
            )
        else:
            report_block = Div(
                "本次面试已结束，但还没有评估报告。到对话里让助手生成（需人工审批）。",
                cls="biz-banner",
            )

    status = session["status"] or "active"
    badge = Span("进行中", cls="badge warn") if status == "active" else Span("已结束", cls="badge ok")
    body = [
        Div(
            Div(
                badge,
                Span(f"面试会话 #{sid}", cls="biz-card-title"),
                A("← 返回列表", href="/interviews", cls="agent-mini-btn", style="text-decoration:none;margin-left:auto;"),
                cls="biz-card-head",
            ),
            Div(f"开始 · {_fmt_dt(session['started_at'])} · 结束 · {_fmt_dt(session['ended_at'] or '')}", cls="biz-meta"),
            Div(f"进度 · 共 {len(questions)} 题 · 已作答 {answered} 题", cls="biz-meta"),
            Div(
                *(
                    [
                        A("▶ 继续面试", href=_chat_prefill_link(f"继续模拟面试，session_id={sid}", autosend=True),
                          cls="agent-mini-btn", style="text-decoration:none;"),
                        A("📊 生成评估报告", href=_chat_prefill_link(f"为 session_id={sid} 的面试生成评估报告", autosend=True),
                          cls="agent-mini-btn", style="text-decoration:none;"),
                    ]
                    if (session["status"] or "active") == "active"
                    else []
                ),
                cls="biz-actions",
            ),
            cls="biz-card glass",
        ),
        H3("问答记录", style="margin:6px 0 0;"),
        Div(transcript, cls="biz-card glass", style="padding:0;overflow:hidden;"),
    ]
    if report_block is not None:
        body.append(H3("评估报告", style="margin:6px 0 0;"))
        body.append(report_block)

    return await _biz_shell(request, user, "interviews", "面试详情", f"会话 · {sid}", body)
