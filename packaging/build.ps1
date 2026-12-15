<#
.SYNOPSIS
    Gera a pasta do aplicativo com o PyInstaller e verifica os executáveis.

.DESCRIPTION
    Etapas, parando no primeiro erro:
      1. confere as ferramentas (uv) e instala o ambiente travado (uv sync --frozen, com o
         grupo "build");
      2. confere a lista de licenças de terceiros e limpa os builds antigos;
      3. roda o PyInstaller (packaging/separador.spec);
      4. copia o FFmpeg (build LGPL, baixada e conferida pelo SHA-256) e as licenças;
      5. testes de fumaça com os EXECUTÁVEIS, num ambiente com PATH reduzido (sem uv, sem
         Python e sem o FFmpeg do sistema, como num PC limpo);
      6. mostra o tamanho da pasta e os 10 maiores componentes.

    Os modelos de IA continuam na pasta de dados do usuário (%LOCALAPPDATA%): se ainda
    não estiverem lá, o teste de "processar" os baixa (precisa de internet).

.PARAMETER FFmpegZip
    Zip de uma build "lgpl-shared" do FFmpeg já baixada. Sem ele, o script usa a build
    fixada abaixo (guardada em packaging/cache depois do primeiro download).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File packaging\build.ps1
#>
[CmdletBinding()]
param(
    [string]$FFmpegZip
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$ProgressPreference = 'SilentlyContinue'  # a barra de progresso deixa o download muito lento
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor
    [Net.SecurityProtocolType]::Tls12

# Build LGPL (sem componentes GPL nem "nonfree") e com DLLs separadas, que podem ser trocadas.
# As tags datadas do FFmpeg-Builds expiram em poucas semanas: o zip fica em packaging/cache
# e, para atualizar, troque a URL e o SHA-256 (ou passe -FFmpegZip).
$FFmpegUrl = 'https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/' +
    'autobuild-2026-12-14-12-45/ffmpeg-n9.1-34-g0cad0744d7-win64-lgpl-shared-9.1.zip'
$FFmpegSha256 = '8bf817dd094cb899615703aeee9a677483000679261118ad839eaf0a702bb187'

$Root = Split-Path -Parent $PSScriptRoot
$Packaging = $PSScriptRoot
$DistRoot = Join-Path $Root 'dist'
$WorkDir = Join-Path $Root 'build\pyinstaller'
$SmokeDir = Join-Path $Root 'build\fumaca'
$CacheDir = Join-Path $Packaging 'cache'
$Timings = [System.Collections.Generic.List[object]]::new()
$BuildClock = [System.Diagnostics.Stopwatch]::StartNew()

# --- Utilitários -------------------------------------------------------------------------

function Write-Step([string]$Message) {
    Write-Host ''
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Stop-Build([string]$Message) {
    throw "ERRO: $Message"
}

function Invoke-Phase([string]$Name, [scriptblock]$Action) {
    Write-Step $Name
    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    & $Action
    $Timings.Add([pscustomobject]@{ Etapa = $Name; Segundos = [math]::Round($clock.Elapsed.TotalSeconds) })
}

function Invoke-Native([string]$Description, [scriptblock]$Command) {
    & $Command
    if ($LASTEXITCODE -ne 0) { Stop-Build "$Description terminou com código $LASTEXITCODE." }
}

function Get-PythonValue([string]$Expression) {
    $value = & uv run --no-sync python -c "from separador import config; print($Expression)"
    if ($LASTEXITCODE -ne 0) { Stop-Build "Não foi possível ler $Expression do config.py." }
    return ($value | Select-Object -Last 1).Trim()
}

function Format-Size([double]$Bytes) {
    if ($Bytes -ge 1GB) { return '{0:N2} GB' -f ($Bytes / 1GB) }
    return '{0:N0} MB' -f ($Bytes / 1MB)
}

function Get-FolderSize([string]$Path) {
    $item = Get-Item -LiteralPath $Path
    if (-not $item.PSIsContainer) { return [double]$item.Length }
    $sum = (Get-ChildItem -LiteralPath $Path -Recurse -File -Force | Measure-Object Length -Sum).Sum
    if ($null -eq $sum) { return 0.0 }
    return [double]$sum
}

function ConvertTo-ArgumentString([string[]]$Arguments) {
    # ProcessStartInfo.Arguments do .NET Framework: aspas em volta do que tiver espaço.
    $quoted = foreach ($argument in $Arguments) {
        if ($argument -match '[\s"]') { '"' + ($argument -replace '"', '\"') + '"' } else { $argument }
    }
    return ($quoted -join ' ')
}

# --- Ambiente reduzido dos testes de fumaça ----------------------------------------------

function Get-CleanPath {
    $windows = $env:SystemRoot
    return @(
        (Join-Path $windows 'System32'),
        $windows,
        (Join-Path $windows 'System32\Wbem'),
        (Join-Path $windows 'System32\WindowsPowerShell\v1.0')
    ) -join ';'
}

function Assert-CleanPath([string]$PathValue) {
    foreach ($folder in $PathValue.Split(';')) {
        foreach ($tool in 'uv.exe', 'python.exe', 'python3.exe', 'ffmpeg.exe', 'ffprobe.exe') {
            if (Test-Path -LiteralPath (Join-Path $folder $tool)) {
                Stop-Build "O PATH reduzido ainda contém $tool em $folder."
            }
        }
    }
}

function Invoke-Smoke {
    param(
        [string]$Exe,
        [string[]]$Arguments = @(),
        [int]$TimeoutSeconds = 600,
        [switch]$NoOutput
    )
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = $Exe
    $info.Arguments = ConvertTo-ArgumentString $Arguments
    $info.WorkingDirectory = $SmokeDir
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    if (-not $NoOutput) {
        $info.RedirectStandardOutput = $true
        $info.RedirectStandardError = $true
        $info.StandardOutputEncoding = [System.Text.Encoding]::UTF8
        $info.StandardErrorEncoding = [System.Text.Encoding]::UTF8
    }
    $info.EnvironmentVariables['PATH'] = $CleanPath
    foreach ($name in 'PYTHONHOME', 'PYTHONPATH', 'PYTHONSTARTUP', 'VIRTUAL_ENV', 'CONDA_PREFIX',
        'UV_PROJECT_ENVIRONMENT', 'UV_PYTHON', 'SEPARADOR_FFMPEG_DIR', 'QT_PLUGIN_PATH',
        'QT_QPA_PLATFORM_PLUGIN_PATH') {
        if ($info.EnvironmentVariables.ContainsKey($name)) { $info.EnvironmentVariables.Remove($name) }
    }
    $info.EnvironmentVariables['PYTHONIOENCODING'] = 'utf-8'
    $process = [System.Diagnostics.Process]::Start($info)
    $stdout = $null
    $stderr = $null
    if (-not $NoOutput) {
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
    }
    if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
        $process.Kill()
        Stop-Build "$([IO.Path]::GetFileName($Exe)) $($info.Arguments) passou de $TimeoutSeconds s."
    }
    $process.WaitForExit()
    $output = ''
    if (-not $NoOutput) { $output = $stdout.Result + $stderr.Result }
    return [pscustomobject]@{ ExitCode = $process.ExitCode; Output = $output }
}

function Assert-Smoke([string]$Name, [object]$Result, [scriptblock]$Check) {
    if ($Result.ExitCode -ne 0 -or -not (& $Check $Result.Output)) {
        Write-Host $Result.Output
        Stop-Build "Teste de fumaça '$Name' falhou (código $($Result.ExitCode))."
    }
    $SmokeResults.Add([pscustomobject]@{ Teste = $Name; Resultado = 'ok' })
    Write-Host "    ok: $Name" -ForegroundColor Green
}

# --- Vídeo sintético ---------------------------------------------------------------------

function New-SpeechWave([string]$Path) {
    Add-Type -AssemblyName System.Speech
    $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
    try {
        $voices = @($synth.GetInstalledVoices() | Where-Object { $_.Enabled })
        if ($voices.Count -eq 0) { Stop-Build 'Nenhuma voz de síntese de fala instalada no Windows.' }
        $english = @($voices | Where-Object { $_.VoiceInfo.Culture.Name -like 'en-*' })
        if ($english.Count -gt 0) {
            $synth.SelectVoice($english[0].VoiceInfo.Name)
            $text = 'Welcome back to the channel. Today we are going to finish the last level ' +
                'of the game. Watch out for the enemies on the left side of the bridge.'
        } else {
            $synth.SelectVoice($voices[0].VoiceInfo.Name)
            $text = 'Bem-vindos de volta ao canal. Hoje vamos terminar a última fase do jogo. ' +
                'Cuidado com os inimigos do lado esquerdo da ponte.'
        }
        $synth.Rate = -1
        $synth.SetOutputToWaveFile($Path)
        $synth.Speak($text)
    } finally {
        $synth.Dispose()
    }
}

function New-SyntheticVideo([string]$FFmpeg, [string]$Folder) {
    $speech = Join-Path $Folder 'fala.wav'
    $video = Join-Path $Folder 'partida sintetica.mkv'
    New-SpeechWave $speech
    # Faixa 0: fala + "música" (220 Hz) ao fundo; faixa 1: microfone (660 Hz), como no OBS.
    $filter = '[0:a]aresample=48000,pan=stereo|c0=c0|c1=c0[fala];' +
        '[1:a]volume=0.15[musica];[fala][musica]amix=inputs=2:duration=first:normalize=0[jogo]'
    $arguments = @(
        '-hide_banner', '-loglevel', 'error', '-y',
        '-i', $speech,
        '-f', 'lavfi', '-i', 'sine=frequency=220:sample_rate=48000',
        '-f', 'lavfi', '-i', 'sine=frequency=660:sample_rate=48000',
        '-f', 'lavfi', '-i', 'color=c=0x23272F:size=320x180:rate=30',
        '-filter_complex', $filter,
        '-map', '3:v', '-map', '[jogo]', '-map', '2:a',
        '-shortest', '-c:v', 'mpeg4', '-q:v', '5', '-c:a', 'aac', '-b:a', '128k',
        '-metadata:s:a:0', 'title=Jogo', '-metadata:s:a:1', 'title=Microfone',
        $video
    )
    $result = Invoke-Smoke -Exe $FFmpeg -Arguments $arguments -TimeoutSeconds 120
    if ($result.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $video)) {
        Write-Host $result.Output
        Stop-Build 'O FFmpeg empacotado não conseguiu gerar o vídeo sintético.'
    }
    return $video
}

# --- Etapas ------------------------------------------------------------------------------

Push-Location $Root
try {
    Invoke-Phase 'Ferramentas e ambiente' {
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
            Stop-Build 'uv não encontrado no PATH. Instale-o (https://docs.astral.sh/uv/) e rode de novo.'
        }
        Invoke-Native 'uv sync' { uv sync --frozen --group build }
        $script:Uv = (Get-Command uv).Source
        $script:AppName = Get-PythonValue 'config.APP_NAME'
        $script:AppVersion = Get-PythonValue 'config.APP_VERSION'
        $script:CliName = Get-PythonValue 'config.CLI_EXECUTABLE_NAME'
        $script:AutotestFlag = Get-PythonValue 'config.GUI_AUTOTEST_FLAG'
        $script:AppLicenseFile = Get-PythonValue 'config.APP_LICENSE_FILENAME'
        $script:NoticesFile = Get-PythonValue 'config.THIRD_PARTY_NOTICES_FILENAME'
        $script:AppDir = Join-Path $DistRoot $AppName
        Write-Host "    $AppName $AppVersion"
    }

    Invoke-Phase 'Licenças de terceiros e limpeza' {
        Invoke-Native 'Verificação das licenças' {
            uv run --no-sync python (Join-Path $Packaging 'licencas.py') verificar
        }
        foreach ($old in $AppDir, $WorkDir, $SmokeDir) {
            if (Test-Path -LiteralPath $old) { Remove-Item -LiteralPath $old -Recurse -Force }
        }
    }

    Invoke-Phase 'PyInstaller' {
        # PATH só com o Windows: as dependências das DLLs vêm do ambiente e do sistema, e
        # não de outras ferramentas instaladas (o OpenSSL do Git, por exemplo).
        $savedPath = $env:PATH
        $env:PATH = Get-CleanPath
        try {
            Invoke-Native 'PyInstaller' {
                & $Uv run --no-sync pyinstaller --noconfirm --clean --log-level WARN `
                    --distpath $DistRoot --workpath $WorkDir (Join-Path $Packaging 'separador.spec')
            }
        } finally {
            $env:PATH = $savedPath
        }
        foreach ($exe in "$AppName.exe", "$CliName.exe") {
            if (-not (Test-Path -LiteralPath (Join-Path $AppDir $exe))) {
                Stop-Build "O PyInstaller não gerou $exe."
            }
        }
    }

    Invoke-Phase 'FFmpeg e licenças' {
        $zip = $FFmpegZip
        if (-not $zip) {
            $zip = Join-Path $CacheDir ([IO.Path]::GetFileName($FFmpegUrl))
            if (-not (Test-Path -LiteralPath $zip)) {
                New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
                Write-Host "    baixando $FFmpegUrl"
                $partial = "$zip.parcial"
                Invoke-WebRequest -Uri $FFmpegUrl -OutFile $partial -UseBasicParsing
                Move-Item -LiteralPath $partial -Destination $zip -Force
            }
            $hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($hash -ne $FFmpegSha256) {
                Stop-Build "SHA-256 inesperado em $zip ($hash). Apague o arquivo e rode de novo."
            }
        }
        $extract = Join-Path $WorkDir 'ffmpeg-zip'
        Expand-Archive -LiteralPath $zip -DestinationPath $extract -Force
        $bin = Get-ChildItem -LiteralPath $extract -Recurse -Directory -Filter bin | Select-Object -First 1
        if ($null -eq $bin) { Stop-Build "Pasta bin não encontrada em $zip." }
        $license = Join-Path $bin.Parent.FullName 'LICENSE.txt'
        $target = Join-Path $AppDir 'ffmpeg'
        New-Item -ItemType Directory -Force -Path $target | Out-Null
        Copy-Item -LiteralPath (Join-Path $bin.FullName 'ffmpeg.exe'), (Join-Path $bin.FullName 'ffprobe.exe'), $license -Destination $target
        Copy-Item -Path (Join-Path $bin.FullName '*.dll') -Destination $target
        $configuration = & (Join-Path $target 'ffmpeg.exe') -hide_banner -buildconf
        if ($LASTEXITCODE -ne 0) { Stop-Build 'O FFmpeg copiado não executa.' }
        if ($configuration -match '--enable-(gpl|nonfree)') {
            Stop-Build 'A build do FFmpeg não é LGPL (tem --enable-gpl ou --enable-nonfree).'
        }
        Invoke-Native 'Cópia das licenças' {
            uv run --no-sync python (Join-Path $Packaging 'licencas.py') copiar $AppDir
        }
        # A página de licença do instalador mostra estes dois, nesta ordem.
        foreach ($name in $AppLicenseFile, $NoticesFile) {
            if (-not (Test-Path -LiteralPath (Join-Path $AppDir $name))) {
                Stop-Build "$name não foi copiado para a pasta do app."
            }
        }
    }

    Invoke-Phase 'Testes de fumaça (PATH reduzido)' {
        $script:CleanPath = Get-CleanPath
        Assert-CleanPath $CleanPath
        $script:SmokeResults = [System.Collections.Generic.List[object]]::new()
        New-Item -ItemType Directory -Force -Path $SmokeDir | Out-Null
        $cli = Join-Path $AppDir "$CliName.exe"
        $gui = Join-Path $AppDir "$AppName.exe"
        $hasNvidia = Test-Path -LiteralPath (Join-Path $env:SystemRoot 'System32\nvidia-smi.exe')

        $result = Invoke-Smoke -Exe $cli -Arguments '--version' -TimeoutSeconds 120
        Assert-Smoke "$CliName.exe --version" $result { param($out) $out -match [regex]::Escape($AppVersion) }

        $result = Invoke-Smoke -Exe $cli -Arguments 'hardware' -TimeoutSeconds 300
        Assert-Smoke "$CliName.exe hardware" $result {
            param($out)
            if (-not $hasNvidia) { return $true }
            ($out -match 'NVIDIA') -and ($out -match 'GPU \(CUDA\)')
        }
        Write-Host ($result.Output.Trim())

        $video = New-SyntheticVideo (Join-Path $AppDir 'ffmpeg\ffmpeg.exe') $SmokeDir
        $output = Join-Path $SmokeDir 'saida'
        $arguments = @('processar', $video, '--faixa', '0', '--precisao', 'rapida', '--saida', $output)
        $result = Invoke-Smoke -Exe $cli -Arguments $arguments -TimeoutSeconds 1800
        $folder = Join-Path $output ([IO.Path]::GetFileNameWithoutExtension($video))
        Assert-Smoke "$CliName.exe processar (vídeo sintético de duas faixas)" $result {
            param($out)
            foreach ($name in 'voz.wav', 'fundo.wav', 'legenda.srt') {
                $file = Join-Path $folder $name
                if (-not (Test-Path -LiteralPath $file) -or (Get-Item -LiteralPath $file).Length -eq 0) {
                    Write-Host "    falta $file"
                    return $false
                }
            }
            (Get-Content -LiteralPath (Join-Path $folder 'legenda.srt') -Raw) -match '-->'
        }
        Write-Host ($result.Output.Trim())
        Write-Host '    legenda.srt:'
        Get-Content -LiteralPath (Join-Path $folder 'legenda.srt') | ForEach-Object { Write-Host "      $_" }

        $result = Invoke-Smoke -Exe $gui -Arguments $AutotestFlag -TimeoutSeconds 300 -NoOutput
        Assert-Smoke "$AppName.exe $AutotestFlag" $result { param($out) $true }
    }

    Write-Step 'Resumo'
    $total = Get-FolderSize $AppDir
    $internal = Join-Path $AppDir '_internal'
    $components = @(Get-ChildItem -LiteralPath $AppDir -Force | Where-Object { $_.Name -ne '_internal' }) +
        @(Get-ChildItem -LiteralPath $internal -Force)
    $largest = $components |
        ForEach-Object { [pscustomobject]@{ Componente = $_.FullName.Substring($AppDir.Length + 1); Bytes = (Get-FolderSize $_.FullName) } } |
        Sort-Object Bytes -Descending | Select-Object -First 10
    Write-Host "Pasta: $AppDir"
    Write-Host "Tamanho total: $(Format-Size $total)"
    Write-Host 'Maiores componentes:'
    $largest | ForEach-Object { Write-Host ('  {0,10}  {1}' -f (Format-Size $_.Bytes), $_.Componente) }
    Write-Host 'Tempo por etapa (s):'
    $Timings | ForEach-Object { Write-Host ('  {0,6}  {1}' -f $_.Segundos, $_.Etapa) }
    Write-Host "Tempo total: $([math]::Round($BuildClock.Elapsed.TotalMinutes, 1)) min"
    Write-Host 'Testes de fumaça:'
    $SmokeResults | ForEach-Object { Write-Host "  $($_.Resultado): $($_.Teste)" }
} finally {
    Pop-Location
}
