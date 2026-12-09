@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0."
title agent-project - LangGraph Dev Server

echo.
echo  ============================================================
echo    agent-project   LangGraph ReAct Agent (FastHTML UI)
echo  ============================================================
echo.

REM ---------------- [1/5] 检查 .env ----------------
echo   [1/5] 检查环境变量配置
if exist ".env" (
  echo         [OK] .env 已存在
) else (
  if exist ".env.example" (
    copy /y ".env.example" ".env" >nul
    echo         [OK] 已从 .env.example 生成 .env
    echo         [! ] 请先编辑 .env 填入 OPENAI_API_KEY / TAVILY_API_KEY
  ) else (
    echo         [WARN] 未找到 .env，也未找到 .env.example
  )
)

REM ---------------- [2/5] 释放端口 ----------------
echo.
echo   [2/5] 检查并释放端口 2024
call :freeport 2024

REM ---------------- [3/5] 环境探测 ----------------
echo.
echo   [3/5] 检测运行环境
set "RUNNER="
if exist ".venv\Scripts\langgraph.exe" set "RUNNER=venv"
if not defined RUNNER (
  where uv >nul 2>nul
  if !errorlevel!==0 set "RUNNER=uv"
)
if not defined RUNNER (
  echo         [ERROR] 未找到 .venv\Scripts\langgraph.exe，系统也没有 uv
  echo.
  echo         请先执行下面两条命令初始化环境：
  echo            pip install uv
  echo            uv sync --dev
  echo.
  if not "%NO_PAUSE%"=="1" pause
  exit /b 1
)
if "!RUNNER!"=="venv" (
  echo         [OK] 使用项目虚拟环境 .venv
) else (
  echo         [OK] 使用 uv run（首次运行会同步依赖，稍慢）
)

REM ---------------- [4/5] 启动服务 ----------------
echo.
echo   [4/5] 启动 LangGraph 开发服务器（新窗口）
if "!RUNNER!"=="uv" goto :run_with_uv
start "agent-project - LangGraph :2024" cmd /k "cd /d "%~dp0." && .venv\Scripts\langgraph.exe dev --no-browser"
goto :run_done
:run_with_uv
start "agent-project - LangGraph :2024" cmd /k "cd /d "%~dp0." && uv run langgraph dev --no-browser"
:run_done

REM ---------------- [5/5] 等待就绪并打开浏览器 ----------------
echo.
echo   [5/5] 等待服务就绪（最多约 2 分钟）
call :waitport 2024 60
netstat -ano | findstr /R /C:":2024 " | findstr /I "LISTENING" >nul 2>nul
if "%errorlevel%"=="0" (
  echo         [OK] 服务已就绪，正在打开浏览器
  start "" http://localhost:2024
) else (
  echo         [WARN] 超时未检测到 2024 端口，请查看 LangGraph 窗口日志
)

echo.
echo  ------------------------------------------------------------
echo    聊天界面 :  http://localhost:2024
echo    API 文档 :  http://localhost:2024/docs
echo    停止服务 :  关闭标题为 "agent-project - LangGraph" 的窗口
echo  ------------------------------------------------------------
echo.
echo  本窗口仅用于启动和显示状态，可以直接关闭，不会影响服务。
echo.
if not "%NO_PAUSE%"=="1" pause
exit /b 0

REM ===================== 子程序 =====================

:freeport
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /R /C:":%~1 " ^| findstr /I "LISTENING"') do (
  echo         [! ] 端口 %~1 被 PID %%p 占用，正在释放
  taskkill /F /PID %%p >nul 2>nul
)
goto :eof

:waitport
set "WP_PORT=%~1"
set "WP_LEFT=%~2"
if not defined WP_LEFT set "WP_LEFT=30"
:waitport_loop
netstat -ano | findstr /R /C:":%WP_PORT% " | findstr /I "LISTENING" >nul 2>nul
if "%errorlevel%"=="0" goto :eof
if %WP_LEFT% LEQ 0 goto :eof
set /a WP_LEFT-=1
timeout /t 2 >nul
goto :waitport_loop
