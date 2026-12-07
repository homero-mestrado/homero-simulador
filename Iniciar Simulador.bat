@echo off
chcp 65001 >nul
title Simulador Homero
cd /d "%~dp0"

rem ---------- 1. Procurar um Python compativel (3.12 ou 3.13) ----------
rem  O Python 3.15 e novo demais: numpy/statsmodels ainda nao instalam nele.
set "PY="
py -3.12 --version >nul 2>&1 && set "PY=py -3.12"
if not defined PY ( py -3.13 --version >nul 2>&1 && set "PY=py -3.13" )
if not defined PY (
    py --version >nul 2>&1
    if errorlevel 1 (
        echo.
        echo  O Python nao esta instalado neste computador.
        echo  Instale pelo site python.org e clique de novo neste icone.
        start "" "https://www.python.org/downloads/"
        pause
        exit /b
    )
    echo.
    echo  Instalando o Python 3.12 ^(versao compativel com as bibliotecas do projeto^)...
    py install 3.12
    py -3.12 --version >nul 2>&1 && set "PY=py -3.12"
)
if not defined PY (
    echo.
    echo  Nao consegui instalar o Python 3.12 automaticamente.
    echo  Mande um print desta janela para o Claude.
    pause
    exit /b
)

rem ---------- 2. Preparar o ambiente ----------
rem  O ambiente fica FORA da pasta Mestrado (em AppData), para nao ir para o
rem  Google Drive nem para o backup: sao milhares de arquivos recriaveis.
set "VENV=%LOCALAPPDATA%\homero-simulador\venv"
set "VPY=%VENV%\Scripts\python.exe"
if exist "%VPY%" (
    "%VPY%" -c "import sys, numpy, statsmodels; assert sys.version_info[:2] in ((3,12),(3,13))" >nul 2>&1
    if errorlevel 1 (
        echo.
        echo  O ambiente anterior esta incompleto. Recriando...
        rmdir /s /q "%VENV%"
    )
)
if not exist "%VPY%" (
    echo.
    echo  Preparando o ambiente com %PY%. Isso leva alguns minutos...
    %PY% -m venv "%VENV%"
    "%VPY%" -m pip install --upgrade pip
    "%VPY%" -m pip install -e . pytest
    "%VPY%" -c "import numpy, statsmodels" >nul 2>&1
    if errorlevel 1 (
        echo.
        echo  A instalacao das bibliotecas falhou. Mande um print desta janela para o Claude.
        pause
        exit /b
    )
    echo.
    echo  Ambiente pronto!
    timeout /t 2 >nul
)
rem  Apaga o ambiente antigo que ficava dentro da pasta do projeto
if exist ".venv\" (
    echo  Removendo o ambiente antigo .venv da pasta do projeto...
    rmdir /s /q ".venv" 2>nul
    if exist ".venv\" echo  Nao consegui apagar .venv agora ^(o Drive pode estar usando^). Apague a pasta manualmente depois.
)

rem ---------- 3. Menu ----------
:menu
cls
echo.
echo  ==============================================
echo     SIMULADOR HOMERO  -  Mestrado PPGMC/UESC
echo  ==============================================
echo.
echo   1 - Ver os cenarios A, B e C (simulador x gabarito)
echo   2 - Rodar todos os testes automaticos
echo   3 - Preparar os dados (COTAHIST, CDI e saltos de preco)
echo   4 - Conferir os eventos com o Yahoo Finance
echo   5 - ARIMA: teste-piloto (2 acoes, 2018 - cerca de 5 min)
echo   6 - ARIMA: rodada completa, janela 12 meses (47 acoes, 2018-2024 - horas; retomavel)
echo   M - MARKOV: votos de 1a e 2a ordem (47 acoes, 2018-2024 - poucos minutos)
echo   P - LSTM: teste-piloto (1 acao, 1 ano - mede o tempo neste computador)
echo   L - LSTM: votos (47 acoes, 2018-2024 - horas; retomavel)
echo   F - Variante com faixa: estavel = variacao ate +-0,5%% (ARIMA e Markov minutos; LSTM horas)
echo   G - Simular a variante com faixa (relatorios com sufixo _faixa_0.5)
echo   7 - Simulacao completa com os votos reais (relatorio no navegador)
echo   8 - Simulacao DEMONSTRACAO (ARIMA real + modelos que faltam aleatorios)
echo   9 - Abrir a pasta do projeto no VS Code
echo   0 - Sair
echo.
set "op="
set /p op=  Escolha uma opcao e tecle Enter:

if "%op%"=="1" ( "%VPY%" mostrar_cenarios.py & pause & goto menu )
if "%op%"=="2" ( "%VPY%" -m pytest -v & pause & goto menu )
if "%op%"=="3" ( "%VPY%" preparar_dados.py & pause & goto menu )
if "%op%"=="4" ( "%VPY%" conferir_yahoo.py & pause & goto menu )
if "%op%"=="5" ( "%VPY%" gerar_votos_arima.py --piloto & pause & goto menu )
if "%op%"=="6" ( "%VPY%" gerar_votos_arima.py & pause & goto menu )
if /i "%op%"=="M" ( "%VPY%" gerar_votos_markov.py & pause & goto menu )
if /i "%op%"=="P" ( call :lstm_libs && "%VPY%" gerar_votos_lstm.py --piloto & pause & goto menu )
if /i "%op%"=="L" ( call :lstm_libs && "%VPY%" gerar_votos_lstm.py & pause & goto menu )
if /i "%op%"=="F" ( "%VPY%" gerar_votos_arima.py --faixa 0.005 & "%VPY%" gerar_votos_markov.py --faixa 0.005 & call :lstm_libs && "%VPY%" gerar_votos_lstm.py --faixa 0.005 & pause & goto menu )
if /i "%op%"=="G" ( "%VPY%" rodar_simulacao.py --sinais dados/sinais/faixa_0.5 & pause & goto menu )
if "%op%"=="7" ( "%VPY%" rodar_simulacao.py & pause & goto menu )
if "%op%"=="8" ( "%VPY%" rodar_simulacao.py --demonstracao & pause & goto menu )
if "%op%"=="9" (
    where code >nul 2>&1 && ( code . ) || ( echo. & echo  VS Code nao encontrado. Baixe em https://code.visualstudio.com & start "" "https://code.visualstudio.com/" & pause )
    goto menu
)
if "%op%"=="0" exit /b
goto menu

:lstm_libs
rem  TensorFlow so e instalado na primeira vez que a LSTM e usada (download grande).
"%VPY%" -c "import tensorflow, sklearn" >nul 2>&1
if errorlevel 1 (
    echo.
    echo  Instalando TensorFlow e scikit-learn ^(so na primeira vez, alguns minutos^)...
    "%VPY%" -m pip install tensorflow scikit-learn
)
"%VPY%" -c "import tensorflow, sklearn" >nul 2>&1
if errorlevel 1 (
    echo  A instalacao do TensorFlow falhou. Mande um print desta janela para o Claude.
    exit /b 1
)
exit /b 0
