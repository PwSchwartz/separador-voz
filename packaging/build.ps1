<#
.SYNOPSIS
    Gera a pasta do aplicativo com o PyInstaller e o instalador com o Inno Setup, e testa os dois.

.DESCRIPTION
    Etapas, parando no primeiro erro:
      1. confere as ferramentas (uv) e instala o ambiente travado (uv sync --frozen, com o
         grupo "build");
      2. confere a lista de licenças de terceiros e limpa os builds antigos;
      3. roda o PyInstaller (packaging/separador.spec);
      4. copia o FFmpeg (build LGPL), o llama.cpp (que executa a tradução), os dois baixados
         e conferidos pelo SHA-256, e as licenças;
      5. testes de fumaça com os EXECUTÁVEIS, num ambiente com PATH reduzido (sem uv, sem
         Python e sem o FFmpeg do sistema, como num PC limpo);
      6. compila o instalador (packaging/installer.iss) com o ISCC do Inno Setup 6, em
         partes: o .exe e os .bin, que precisam ficar na mesma pasta;
      7. testes de fumaça com o INSTALADOR, numa pasta temporária: recusa quando falta um
         .bin, instalação silenciosa, executáveis instalados, reinstalação por cima e
         desinstalação silenciosa; no fim confere que nada do teste ficou em "Aplicativos
         instalados" nem no PATH;
      8. mostra o tamanho da pasta, os 10 maiores componentes e as partes do instalador.

    Nenhum teste depende de interação: um processo testado que abra uma janela (fora a do
    próprio app, no autoteste) é encerrado, e o build falha mostrando o título dela.

    Os modelos de IA continuam na pasta de dados do usuário (%LOCALAPPDATA%): se ainda
    não estiverem lá, os testes de "processar" e "traduzir" os baixam (precisa de
    internet). A desinstalação de teste é silenciosa e, por isso, nunca apaga esses dados.

.PARAMETER FFmpegZip
    Zip de uma build "lgpl-shared" do FFmpeg já baixada. Sem ele, o script usa a build
    fixada abaixo (guardada em packaging/cache depois do primeiro download).

.PARAMETER SemInstalador
    Para depois dos testes de fumaça dos executáveis (não compila nem testa o instalador).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File packaging\build.ps1

.PARAMETER SemGPU
    Para máquinas sem GPU NVIDIA (como as do GitHub Actions): o teste de "hardware" aceita
    só a CPU, e o de "processar" roda na CPU.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File packaging\build.ps1 -SemInstalador
#>
[CmdletBinding()]
param(
    [string]$FFmpegZip,
    [switch]$SemInstalador,
    [switch]$SemGPU
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$ProgressPreference = 'SilentlyContinue'  # a barra de progresso deixa o download muito lento
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor
    [Net.SecurityProtocolType]::Tls12

# Build LGPL (sem componentes GPL nem "nonfree") e com DLLs separadas, que podem ser trocadas.
# As tags diárias do FFmpeg-Builds expiram em poucas semanas; as do último dia do mês ficam
# por muito mais tempo. Use sempre uma de fim de mês: o GitHub Actions baixa daqui a cada
# versão publicada. Ao trocar a URL e o SHA-256, atualize o LICENCAS-TERCEIROS.txt.
$FFmpegUrl = 'https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/' +
    'autobuild-2026-11-30-12-45/ffmpeg-n9.1-7-gb19b76de55-win64-lgpl-shared-9.1.zip'
$FFmpegSha256 = '6a8af335105d39a89a4314b03d913e5e2d37a54301ba3c88e9d4a02b04fdced7'

# Compressão do instalador: lzma2/ultra64 (o nível máximo, no installer.iss). Dividir em
# blocos comprimidos em paralelo deixa a compilação bem mais rápida e o arquivo quase igual.
$LzmaBlockThreads = [math]::Min(8, [Environment]::ProcessorCount)
# O GitHub recusa arquivos de 2 GiB ou mais numa Release; as partes ficam abaixo disto.
$MaxPartBytes = 1.9GB

$Root = Split-Path -Parent $PSScriptRoot
$Packaging = $PSScriptRoot
$DistRoot = Join-Path $Root 'dist'
$WorkDir = Join-Path $Root 'build\pyinstaller'
$SmokeDir = Join-Path $Root 'build\fumaca'
$CacheDir = Join-Path $Packaging 'cache'
$InstallerWorkDir = Join-Path $Root 'build\instalador'
$InstallerOutputDir = Join-Path $Packaging 'output'
$UninstallRoot = 'Software\Microsoft\Windows\CurrentVersion\Uninstall'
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

# --- Processos testados: sem janelas e sem espera infinita --------------------------------

Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;

public static class SmokeWindows
{
    private delegate bool EnumProc(IntPtr window, IntPtr state);
    [StructLayout(LayoutKind.Sequential)] private struct Rect { public int L, T, R, B; }
    [DllImport("user32.dll")] private static extern bool EnumWindows(EnumProc proc, IntPtr state);
    [DllImport("user32.dll")] private static extern uint GetWindowThreadProcessId(IntPtr window, out uint id);
    [DllImport("user32.dll")] private static extern bool IsWindowVisible(IntPtr window);
    [DllImport("user32.dll")] private static extern bool GetWindowRect(IntPtr window, out Rect rect);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int GetWindowText(IntPtr window, StringBuilder text, int size);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int GetClassName(IntPtr window, StringBuilder text, int size);

    // Janelas visíveis (com área) dos processos: "classe: título".
    public static string[] Visible(int[] processIds)
    {
        var wanted = new HashSet<uint>();
        foreach (int id in processIds) { wanted.Add((uint)id); }
        var found = new List<string>();
        EnumWindows((window, state) =>
        {
            uint id;
            Rect rect;
            GetWindowThreadProcessId(window, out id);
            if (wanted.Contains(id) && IsWindowVisible(window) && GetWindowRect(window, out rect)
                && rect.R > rect.L && rect.B > rect.T)
            {
                var name = new StringBuilder(256);
                var title = new StringBuilder(512);
                GetClassName(window, name, name.Capacity);
                GetWindowText(window, title, title.Capacity);
                found.Add(name + ": " + title);
            }
            return true;
        }, IntPtr.Zero);
        return found.ToArray();
    }
}
'@

# Processo em teste e os que ele abriu (o instalador e o desinstalador se relançam de uma
# cópia temporária). Quem já entrou continua na lista mesmo se o pai terminar.
$TrackedProcesses = [System.Collections.Generic.HashSet[int]]::new()

function Update-TrackedProcesses {
    $all = @(Get-CimInstance -Query 'SELECT ProcessId, ParentProcessId FROM Win32_Process')
    do {
        $before = $TrackedProcesses.Count
        foreach ($item in $all) {
            if ($TrackedProcesses.Contains([int]$item.ParentProcessId)) {
                $TrackedProcesses.Add([int]$item.ProcessId) | Out-Null
            }
        }
    } while ($TrackedProcesses.Count -gt $before)
}

function Stop-TrackedProcesses {
    Update-TrackedProcesses
    foreach ($id in $TrackedProcesses) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }
}

function Assert-NoWindows([string]$Name, [switch]$AllowAppWindow) {
    # A caixa de diálogo padrão do Windows (#32770) nunca é aceita: é como aparecem os
    # erros do executável. -AllowAppWindow libera só as janelas do próprio app (autoteste).
    Update-TrackedProcesses
    $windows = @([SmokeWindows]::Visible(@($TrackedProcesses)))
    if ($AllowAppWindow) { $windows = @($windows | Where-Object { $_ -like '#32770:*' }) }
    if ($windows.Count -gt 0) {
        Stop-TrackedProcesses
        Stop-Build "$Name abriu uma janela durante o teste ($($windows -join '; '))."
    }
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
        [switch]$NoOutput,
        [switch]$AllowAppWindow,
        [string]$PathValue = $CleanPath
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
    $info.EnvironmentVariables['PATH'] = $PathValue
    foreach ($name in 'PYTHONHOME', 'PYTHONPATH', 'PYTHONSTARTUP', 'VIRTUAL_ENV', 'CONDA_PREFIX',
        'UV_PROJECT_ENVIRONMENT', 'UV_PYTHON', 'SEPARADOR_FFMPEG_DIR', 'SEPARADOR_LLAMA_DIR',
        'QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH') {
        if ($info.EnvironmentVariables.ContainsKey($name)) { $info.EnvironmentVariables.Remove($name) }
    }
    $info.EnvironmentVariables['PYTHONIOENCODING'] = 'utf-8'
    $process = [System.Diagnostics.Process]::Start($info)
    $TrackedProcesses.Clear()
    $TrackedProcesses.Add($process.Id) | Out-Null
    $name = [IO.Path]::GetFileName($Exe)
    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    $stdout = $null
    $stderr = $null
    if (-not $NoOutput) {
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
    }
    while (-not $process.WaitForExit(500)) {
        Assert-NoWindows $name -AllowAppWindow:$AllowAppWindow
        if ($clock.Elapsed.TotalSeconds -gt $TimeoutSeconds) {
            Stop-TrackedProcesses
            Stop-Build "$name $($info.Arguments) passou de $TimeoutSeconds s."
        }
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

# --- Instalador --------------------------------------------------------------------------

function Find-Iscc {
    # Caminhos padrão do Inno Setup 6 (para todos os usuários e só para o usuário atual).
    $candidates = @()
    if (${env:ProgramFiles(x86)}) {
        $candidates += Join-Path ${env:ProgramFiles(x86)} 'Inno Setup 6\ISCC.exe'
    }
    $candidates += Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 6\ISCC.exe'
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) { return $candidate }
    }
    Stop-Build ("ISCC.exe (Inno Setup 6) não encontrado em:`n  " + ($candidates -join "`n  ") +
        "`nInstale o Inno Setup 6 ou rode com -SemInstalador para gerar só a pasta do app.")
}

function New-InstallerLicense([string]$Path) {
    # A página de licença mostra primeiro a licença do app e depois as de terceiros.
    $rule = '=' * 78
    $parts = foreach ($name in $AppLicenseFile, $NoticesFile) {
        $text = [IO.File]::ReadAllText((Join-Path $AppDir $name))
        "$rule`r`n$name`r`n$rule`r`n`r`n" + ($text.Trim() -replace '\r?\n', "`r`n")
    }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Path) | Out-Null
    [IO.File]::WriteAllText($Path, ($parts -join "`r`n`r`n`r`n") + "`r`n", (New-Object System.Text.UTF8Encoding $true))
}

function Invoke-Iscc([string]$LicenseFile) {
    $arguments = @(
        '/Q',
        "/DAppId=$InstallerAppId",
        "/DAppName=$AppName",
        "/DAppVersion=$AppVersion",
        "/DGuiExe=$AppName.exe",
        "/DCliName=$CliName",
        "/DAppMutex=$AppMutex",
        "/DSourceDir=$AppDir",
        "/DLicenseFile=$LicenseFile",
        "/DIconFile=$(Join-Path $Packaging 'icone.ico')",
        "/DOutputDir=$InstallerOutputDir",
        "/DOutputBaseFilename=$InstallerBaseName",
        "/DReleasesUrl=$ReleasesUrl",
        "/DLzmaBlockThreads=$LzmaBlockThreads",
        (Join-Path $Packaging 'installer.iss')
    )
    Invoke-Native 'ISCC' { & $Iscc @arguments }
}

function Get-InstallerParts {
    # O .exe e os .bin desta versão, na ordem em que o instalador os lê.
    $bins = @(Get-ChildItem -LiteralPath $InstallerOutputDir -Filter "$InstallerBaseName-*.bin" -File |
        Sort-Object { [int]($_.BaseName -replace '^.*-', '') })
    return @(Get-Item -LiteralPath $InstallerPath) + $bins
}

function Test-MissingPart([IO.FileInfo]$Missing, [string]$Directory, [string]$Log) {
    # Uma pasta com todas as partes menos uma (links, sem copiar 2 GB; por isso ela fica no
    # mesmo disco do instalador). Deve recusar sozinho, sem janela e sem instalar nada.
    $folder = Join-Path $InstallerWorkDir 'sem-uma-parte'
    if (Test-Path -LiteralPath $folder) { Remove-Item -LiteralPath $folder -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $folder | Out-Null
    foreach ($part in Get-InstallerParts) {
        if ($part.Name -ne $Missing.Name) {
            New-Item -ItemType HardLink -Path (Join-Path $folder $part.Name) -Value $part.FullName | Out-Null
        }
    }
    $result = Invoke-SilentInstall $Directory $Log -Installer (Join-Path $folder "$InstallerBaseName.exe") -TimeoutSeconds 120
    Remove-Item -LiteralPath $folder -Recurse -Force
    $message = "Falta um arquivo do instalador: $($Missing.Name)"
    $logText = if (Test-Path -LiteralPath $Log) { Get-Content -LiteralPath $Log -Raw -Encoding UTF8 } else { '' }
    $refused = $result.ExitCode -ne 0 -and $logText.Contains($message) -and
        -not (Test-Path -LiteralPath $Directory) -and @(Get-AppUninstallEntries).Count -eq 0
    if ($refused) { return [pscustomobject]@{ ExitCode = 0; Output = $message } }
    return [pscustomobject]@{
        ExitCode = -1
        Output = "sem $($Missing.Name): código $($result.ExitCode), em vez de recusar com '$message'"
    }
}

function Get-UserPathValue {
    # O PATH do usuário como está no registro (sem expandir %VARIAVEIS%) e o tipo do valor.
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment')
    if ($null -eq $key) { return $null }
    try {
        if (-not ($key.GetValueNames() -contains 'Path')) { return $null }
        $options = [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames
        return [pscustomobject]@{
            Value = [string]$key.GetValue('Path', '', $options)
            Kind = $key.GetValueKind('Path')
        }
    } finally {
        $key.Dispose()
    }
}

function Test-SameUserPath([object]$Left, [object]$Right) {
    if ($null -eq $Left -or $null -eq $Right) { return ($null -eq $Left) -and ($null -eq $Right) }
    return ($Left.Value -ceq $Right.Value) -and ($Left.Kind -eq $Right.Kind)
}

function Restore-UserPath([object]$Original) {
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
    try {
        if ($null -ne $Original) {
            $key.SetValue('Path', $Original.Value, $Original.Kind)
        } elseif ($key.GetValueNames() -contains 'Path') {
            $key.DeleteValue('Path')
        }
    } finally {
        $key.Dispose()
    }
}

function Get-PathEntryCount([object]$UserPath, [string]$Entry) {
    if ($null -eq $UserPath) { return 0 }
    $wanted = $Entry.TrimEnd('\')
    return @($UserPath.Value.Split(';') | Where-Object { $_.TrimEnd('\') -ieq $wanted }).Count
}

function Get-AppUninstallEntries {
    # Entradas de "Aplicativos instalados" do app: pelo AppId ou pelo nome exibido.
    $views = @(
        @{ Where = 'HKCU'; Hive = 'CurrentUser'; View = 'Registry64' },
        @{ Where = 'HKLM'; Hive = 'LocalMachine'; View = 'Registry64' },
        @{ Where = 'HKLM (32 bits)'; Hive = 'LocalMachine'; View = 'Registry32' }
    )
    foreach ($view in $views) {
        $base = [Microsoft.Win32.RegistryKey]::OpenBaseKey($view.Hive, $view.View)
        $root = $base.OpenSubKey($UninstallRoot)
        if ($null -eq $root) { continue }
        foreach ($name in $root.GetSubKeyNames()) {
            $entry = $root.OpenSubKey($name)
            if ($null -eq $entry) { continue }
            $display = [string]$entry.GetValue('DisplayName', '')
            if ($name -eq $UninstallKeyName -or $display -eq $AppName) {
                [pscustomobject]@{
                    Where = $view.Where
                    Key = $name
                    Version = [string]$entry.GetValue('DisplayVersion', '')
                    Location = [string]$entry.GetValue('InstallLocation', '')
                    Uninstaller = ([string]$entry.GetValue('UninstallString', '')).Trim('"')
                }
            }
            $entry.Dispose()
        }
        $root.Dispose()
        $base.Dispose()
    }
}

function Test-AppRunning {
    foreach ($name in $AppMutex, "Global\$AppMutex") {
        $mutex = $null
        if ([System.Threading.Mutex]::TryOpenExisting($name, [ref]$mutex)) {
            $mutex.Dispose()
            return $true
        }
    }
    return $false
}

function Get-StartMenuShortcut {
    return Join-Path ([Environment]::GetFolderPath('Programs')) "$AppName.lnk"
}

function Assert-NoRealInstallation {
    # Os testes instalam e desinstalam numa pasta temporária: nunca mexem numa instalação de
    # verdade. Se houver uma, o build para em vez de arriscar removê-la.
    $existing = @(Get-AppUninstallEntries)
    if ($existing.Count -gt 0) {
        $where = ($existing | ForEach-Object { "$($_.Where) $($_.Location)" }) -join '; '
        Stop-Build ("O $AppName já está instalado neste PC ($where). Os testes do instalador não " +
            'mexem numa instalação de verdade: desinstale-a antes ou rode com -SemInstalador.')
    }
    if (Test-Path -LiteralPath "HKCU:\$AppSettingsKey") {
        Stop-Build "A chave HKCU\$AppSettingsKey já existe (instalação anterior?). Rode com -SemInstalador."
    }
    if (Test-Path -LiteralPath (Get-StartMenuShortcut)) {
        Stop-Build "O atalho $(Get-StartMenuShortcut) já existe (instalação anterior?). Rode com -SemInstalador."
    }
    if (Test-AppRunning) { Stop-Build "Feche o $AppName antes de testar o instalador." }
}

function Get-FolderSnapshot([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return 'ausente' }
    $files = @(Get-ChildItem -LiteralPath $Path -Recurse -File -Force)
    $bytes = ($files | Measure-Object Length -Sum).Sum
    return "$($files.Count) arquivos, $bytes bytes"
}

function Invoke-SilentInstall {
    param(
        [string]$Directory,
        [string]$Log,
        [string]$Installer = $InstallerPath,
        [int]$TimeoutSeconds = 1800
    )
    $arguments = @('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/CURRENTUSER',
        "/DIR=$Directory", '/TASKS=addtopath', "/LOG=$Log")
    return Invoke-Smoke -Exe $Installer -Arguments $arguments -TimeoutSeconds $TimeoutSeconds -NoOutput
}

function Test-Installed([string]$Directory) {
    foreach ($name in "$AppName.exe", "$CliName.exe", $AppLicenseFile, $NoticesFile,
        'ffmpeg\ffmpeg.exe', 'llama\llama-server.exe', '_internal', 'unins000.exe') {
        if (-not (Test-Path -LiteralPath (Join-Path $Directory $name))) {
            Write-Host "    falta $name na pasta instalada"
            return $false
        }
    }
    $entries = @(Get-AppUninstallEntries)
    if ($entries.Count -ne 1 -or $entries[0].Where -ne 'HKCU' -or $entries[0].Version -ne $AppVersion) {
        Write-Host "    entradas em Aplicativos instalados: $($entries | Out-String)"
        return $false
    }
    $count = Get-PathEntryCount (Get-UserPathValue) $Directory
    if ($count -ne 1) {
        Write-Host "    a pasta aparece $count vez(es) no PATH do usuário"
        return $false
    }
    if (-not (Test-Path -LiteralPath (Get-StartMenuShortcut))) {
        Write-Host '    falta o atalho no menu Iniciar'
        return $false
    }
    return $true
}

function Wait-Uninstalled([string]$Directory, [int]$TimeoutSeconds = 180) {
    # O desinstalador do Inno se copia para a pasta temporária e termina antes de acabar.
    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    while ($clock.Elapsed.TotalSeconds -lt $TimeoutSeconds) {
        if (-not (Test-Path -LiteralPath $Directory) -and @(Get-AppUninstallEntries).Count -eq 0) {
            return $true
        }
        Assert-NoWindows 'O desinstalador'
        Start-Sleep -Milliseconds 500
    }
    return $false
}

function Invoke-SilentUninstall([string]$Directory, [string]$Log) {
    $entry = @(Get-AppUninstallEntries | Where-Object { $_.Where -eq 'HKCU' }) | Select-Object -First 1
    if ($null -eq $entry) { Stop-Build 'A instalação de teste não aparece em Aplicativos instalados.' }
    $arguments = @('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', "/LOG=$Log")
    $result = Invoke-Smoke -Exe $entry.Uninstaller -Arguments $arguments -TimeoutSeconds 300 -NoOutput
    if ($result.ExitCode -eq 0 -and -not (Wait-Uninstalled $Directory)) {
        return [pscustomobject]@{ ExitCode = -1; Output = 'a desinstalação não terminou a tempo' }
    }
    return $result
}

function Remove-TestInstallation([string]$TestRoot, [object]$OriginalPath) {
    # Limpeza depois de um teste que falhou no meio: desfaz só o que é da pasta de teste.
    $isTest = { param($entry) $entry.Location -and
        $entry.Location.StartsWith($TestRoot, [StringComparison]::OrdinalIgnoreCase) }
    foreach ($entry in @(Get-AppUninstallEntries | Where-Object { & $isTest $_ })) {
        if (Test-Path -LiteralPath $entry.Uninstaller) {
            Write-Host "    desinstalando a instalação de teste que sobrou em $($entry.Location)"
            Invoke-Smoke -Exe $entry.Uninstaller -Arguments @('/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART') `
                -TimeoutSeconds 300 -NoOutput | Out-Null
            Wait-Uninstalled $entry.Location | Out-Null
        }
    }
    foreach ($entry in @(Get-AppUninstallEntries | Where-Object { (& $isTest $_) -and $_.Where -eq 'HKCU' })) {
        Remove-Item -LiteralPath "HKCU:\$UninstallRoot\$($entry.Key)" -Recurse -Force
    }
    $shortcut = Get-StartMenuShortcut
    if (Test-Path -LiteralPath $shortcut) {
        $target = (New-Object -ComObject WScript.Shell).CreateShortcut($shortcut).TargetPath
        if ($target.StartsWith($TestRoot, [StringComparison]::OrdinalIgnoreCase)) {
            Remove-Item -LiteralPath $shortcut -Force
        }
    }
    # A chave não existia antes dos testes (Assert-NoRealInstallation): é do teste.
    if (Test-Path -LiteralPath "HKCU:\$AppSettingsKey") {
        Remove-Item -LiteralPath "HKCU:\$AppSettingsKey" -Recurse -Force
    }
    if (-not (Test-SameUserPath (Get-UserPathValue) $OriginalPath)) {
        Write-Host '    restaurando o PATH do usuário'
        Restore-UserPath $OriginalPath
    }
    if (Test-Path -LiteralPath $TestRoot) { Remove-Item -LiteralPath $TestRoot -Recurse -Force }
}

# --- Legenda traduzida --------------------------------------------------------------------

function Get-SubtitleParts([string]$Path) {
    # O início do primeiro bloco, o fim do último e o texto de uma legenda .srt.
    $lines = @(Get-Content -LiteralPath $Path -Encoding UTF8)
    $times = @($lines | Where-Object { $_ -match '-->' })
    if ($times.Count -eq 0) { return $null }
    return [pscustomobject]@{
        Start = ($times[0] -split ' --> ')[0]
        End = ($times[-1] -split ' --> ')[1]
        Text = (@($lines | Where-Object { $_ -match '\p{L}' }) -join ' ').Trim()
    }
}

function Test-Translated([string]$Original, [string]$Translated) {
    if (-not (Test-Path -LiteralPath $Translated)) {
        Write-Host "    falta $Translated"
        return $false
    }
    $before = Get-SubtitleParts $Original
    $after = Get-SubtitleParts $Translated
    return $null -ne $after -and $after.Start -eq $before.Start -and $after.End -eq $before.End -and
        $after.Text -and $after.Text -ne $before.Text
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
        if (-not $SemInstalador) {
            # Procurado já no início, para não descobrir a falta dele depois do build longo.
            $script:Iscc = Find-Iscc
            Write-Host "    ISCC: $Iscc"
            $script:InstallerAppId = Get-PythonValue 'config.INSTALLER_APP_ID'
            $script:ReleasesUrl = Get-PythonValue 'config.RELEASES_URL'
            $script:AppMutex = Get-PythonValue 'config.APP_MUTEX_NAME'
            $script:DataDir = Get-PythonValue 'config.app_data_dir()'
            $script:ModelsDir = Get-PythonValue 'config.MODELS_DIR'
            $script:PreferencesFile = Join-Path $DataDir (Get-PythonValue 'config.PREFERENCES_FILENAME')
            $script:UninstallKeyName = "{$InstallerAppId}_is1"
            $script:AppSettingsKey = "Software\$AppName"
            $script:InstallerBaseName = "$($AppName -replace '\s', '')-$AppVersion-instalador"
            $script:InstallerPath = Join-Path $InstallerOutputDir "$InstallerBaseName.exe"
        }
    }

    Invoke-Phase 'Licenças de terceiros e limpeza' {
        Invoke-Native 'Verificação das licenças' {
            uv run --no-sync python (Join-Path $Packaging 'licencas.py') verificar
        }
        foreach ($old in $AppDir, $WorkDir, $SmokeDir, $InstallerWorkDir) {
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

    Invoke-Phase 'FFmpeg, llama.cpp e licenças' {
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
        $llama = Join-Path $AppDir 'llama'
        Invoke-Native 'Cópia do llama.cpp' {
            uv run --no-sync python (Join-Path $Packaging 'llama_cpp.py') $llama
        }
        # O llama-server é outro processo: num PC sem o runtime do Visual C++, só acha estas
        # DLLs se estiverem ao lado dele.
        foreach ($name in 'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll') {
            Copy-Item -LiteralPath (Join-Path $AppDir "_internal\$name") -Destination $llama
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
        # Lidos só em vídeos em japonês ou chinês: a falta não apareceria nos testes abaixo.
        foreach ($name in 'ja.json', 'zh-hans.json') {
            if (-not (Test-Path -LiteralPath (Join-Path $AppDir "_internal\budoux\models\$name"))) {
                Stop-Build "O modelo $name do BudouX não foi incluído no app."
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
            if ($SemGPU -or -not $hasNvidia) { return $out -match 'CPU' }
            ($out -match 'NVIDIA') -and ($out -match 'GPU \(CUDA\)')
        }
        Write-Host ($result.Output.Trim())

        $video = New-SyntheticVideo (Join-Path $AppDir 'ffmpeg\ffmpeg.exe') $SmokeDir
        $output = Join-Path $SmokeDir 'saida'
        $arguments = @('processar', $video, '--faixa', '0', '--precisao', 'rapida', '--separar-falantes',
            '--saida', $output)
        if ($SemGPU) { $arguments += @('--dispositivo', 'cpu') }
        $result = Invoke-Smoke -Exe $cli -Arguments $arguments -TimeoutSeconds 1800
        $folder = Join-Path $output ([IO.Path]::GetFileNameWithoutExtension($video))
        Assert-Smoke "$CliName.exe processar (vídeo sintético de duas faixas)" $result {
            param($out)
            # Se a separação das falas falhar, o app só avisa: o teste é que precisa acusar.
            if ($out -match 'sem\s+separar\s+as\s+falas') { return $false }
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

        # Na CPU, para valer em qualquer máquina. O espanhol é diferente dos dois idiomas em que a
        # fala sintética pode estar.
        $original = Join-Path $folder 'legenda.srt'
        $translated = Join-Path $folder 'legenda.es.srt'
        $result = Invoke-Smoke -Exe $cli -TimeoutSeconds 1800 `
            -Arguments @('traduzir', $original, '--para', 'es', '--dispositivo', 'cpu')
        Assert-Smoke "$CliName.exe traduzir (Hy-MT3 1.8B na CPU)" $result {
            param($out)
            Test-Translated $original $translated
        }
        Write-Host ($result.Output.Trim())
        Write-Host '    legenda.es.srt:'
        Get-Content -LiteralPath $translated -Encoding UTF8 | ForEach-Object { Write-Host "      $_" }

        $result = Invoke-Smoke -Exe $gui -Arguments $AutotestFlag -TimeoutSeconds 300 -NoOutput -AllowAppWindow
        Assert-Smoke "$AppName.exe $AutotestFlag" $result { param($out) $true }
    }

    if (-not $SemInstalador) {
        Invoke-Phase 'Instalador (Inno Setup)' {
            $license = Join-Path $InstallerWorkDir 'licenca.txt'
            New-InstallerLicense $license
            New-Item -ItemType Directory -Force -Path $InstallerOutputDir | Out-Null
            # Só as partes desta versão são substituídas.
            Get-ChildItem -LiteralPath $InstallerOutputDir -Filter "$InstallerBaseName*" -File |
                Remove-Item -Force
            Invoke-Iscc $license
            if (-not (Test-Path -LiteralPath $InstallerPath)) { Stop-Build "O ISCC não gerou $InstallerPath." }
            $parts = @(Get-InstallerParts)
            if ($parts.Count -lt 2) { Stop-Build 'O ISCC não gerou os arquivos .bin do instalador.' }
            foreach ($part in $parts) {
                Write-Host ('    {0,14:N0} bytes  {1}' -f $part.Length, $part.Name)
                if ($part.Length -ge $MaxPartBytes) {
                    Stop-Build "$($part.Name) passa de $(Format-Size $MaxPartBytes), o limite por parte."
                }
            }
        }

        Invoke-Phase 'Testes de fumaça do instalador' {
            Assert-NoRealInstallation
            # Não usa GetTempPath: ele pode vir com nomes curtos (C:\Users\RUNNER~1\...), que
            # não batem com os caminhos que o instalador grava.
            $tempDir = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Temp'
            $testRoot = Join-Path $tempDir ('separador-instalador-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
            $installDir = Join-Path $testRoot "Programas\$AppName"
            $logs = Join-Path $testRoot 'logs'
            New-Item -ItemType Directory -Force -Path $logs | Out-Null
            $originalPath = Get-UserPathValue
            $modelsBefore = Get-FolderSnapshot $ModelsDir
            $preferencesBefore = Test-Path -LiteralPath $PreferencesFile
            Write-Host "    pasta de teste: $installDir"
            try {
                foreach ($part in @(Get-InstallerParts | Where-Object { $_.Extension -eq '.bin' })) {
                    $result = Test-MissingPart $part $installDir (Join-Path $logs "sem-$($part.BaseName).log")
                    Assert-Smoke "recusa, sem janela, quando falta $($part.Name)" $result { param($out) $true }
                }

                $result = Invoke-SilentInstall $installDir (Join-Path $logs 'instalacao.log')
                Assert-Smoke 'instalação silenciosa (por usuário, com o PATH)' $result {
                    param($out) Test-Installed $installDir
                }

                $cli = Join-Path $installDir "$CliName.exe"
                $result = Invoke-Smoke -Exe $cli -Arguments '--version' -TimeoutSeconds 120
                Assert-Smoke "$CliName.exe --version (instalado)" $result {
                    param($out) $out -match [regex]::Escape($AppVersion)
                }
                Write-Host "      $($result.Output.Trim())"

                # O comando curto, achado pelo PATH que o instalador gravou para o usuário.
                $userPath = $CleanPath + ';' + (Get-UserPathValue).Value
                $cmd = Join-Path $env:SystemRoot 'System32\cmd.exe'
                $result = Invoke-Smoke -Exe $cmd -Arguments @('/d', '/c', "$CliName --version") `
                    -TimeoutSeconds 120 -PathValue $userPath
                Assert-Smoke "$CliName --version (pelo PATH do usuário)" $result {
                    param($out) $out -match [regex]::Escape($AppVersion)
                }

                $gui = Join-Path $installDir "$AppName.exe"
                $result = Invoke-Smoke -Exe $gui -Arguments $AutotestFlag -TimeoutSeconds 300 -NoOutput -AllowAppWindow
                Assert-Smoke "$AppName.exe $AutotestFlag (instalado)" $result { param($out) $true }

                $result = Invoke-SilentInstall $installDir (Join-Path $logs 'reinstalacao.log')
                Assert-Smoke 'reinstalação por cima (atualização)' $result {
                    param($out) Test-Installed $installDir
                }

                $result = Invoke-SilentUninstall $installDir (Join-Path $logs 'desinstalacao.log')
                Assert-Smoke 'desinstalação silenciosa' $result {
                    param($out)
                    $checks = [ordered]@{
                        'pasta do programa removida' = -not (Test-Path -LiteralPath $installDir)
                        'PATH do usuário igual ao original' = Test-SameUserPath (Get-UserPathValue) $originalPath
                        'atalho do menu Iniciar removido' = -not (Test-Path -LiteralPath (Get-StartMenuShortcut))
                        "HKCU\$AppSettingsKey removida" = -not (Test-Path -LiteralPath "HKCU:\$AppSettingsKey")
                        'dados do usuário mantidos' = Test-Path -LiteralPath $DataDir
                        'modelos intactos' = (Get-FolderSnapshot $ModelsDir) -eq $modelsBefore
                        'preferências intocadas' = (Test-Path -LiteralPath $PreferencesFile) -eq $preferencesBefore
                    }
                    foreach ($check in $checks.GetEnumerator()) {
                        if (-not $check.Value) { Write-Host "    falhou: $($check.Key)" }
                    }
                    -not ($checks.Values -contains $false)
                }
                Write-Host "      modelos: $modelsBefore (mantidos)"
            } catch {
                foreach ($log in Get-ChildItem -LiteralPath $logs -Filter '*.log' -ErrorAction SilentlyContinue) {
                    Write-Host "    --- fim de $($log.Name):"
                    Get-Content -LiteralPath $log.FullName -Tail 15 | ForEach-Object { Write-Host "      $_" }
                }
                throw
            } finally {
                Remove-TestInstallation $testRoot $originalPath
            }

            $leftovers = @(Get-AppUninstallEntries)
            $clean = ($leftovers.Count -eq 0) -and -not (Test-Path -LiteralPath $testRoot) -and
                (Test-SameUserPath (Get-UserPathValue) $originalPath)
            if (-not $clean) {
                $leftovers | Format-Table | Out-String | Write-Host
                Stop-Build 'Os testes do instalador deixaram restos (Aplicativos instalados, PATH ou pasta temporária).'
            }
            $SmokeResults.Add([pscustomobject]@{ Teste = 'nada do teste ficou em Aplicativos instalados, no PATH nem na pasta temporária'; Resultado = 'ok' })
            Write-Host '    ok: nada do teste ficou em Aplicativos instalados, no PATH nem na pasta temporária' -ForegroundColor Green
        }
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
    if ($SemInstalador) {
        Write-Host 'Instalador: não gerado (-SemInstalador).'
    } else {
        Write-Host "Instalador: $InstallerOutputDir"
        $parts = @(Get-InstallerParts)
        $parts | ForEach-Object { Write-Host ('  {0,10}  {1}' -f (Format-Size $_.Length), $_.Name) }
        Write-Host "Tamanho do instalador: $(Format-Size ($parts | Measure-Object Length -Sum).Sum)"
    }
    Write-Host 'Tempo por etapa (s):'
    $Timings | ForEach-Object { Write-Host ('  {0,6}  {1}' -f $_.Segundos, $_.Etapa) }
    Write-Host "Tempo total: $([math]::Round($BuildClock.Elapsed.TotalMinutes, 1)) min"
    Write-Host 'Testes de fumaça:'
    $SmokeResults | ForEach-Object { Write-Host "  $($_.Resultado): $($_.Teste)" }
} finally {
    Pop-Location
}
