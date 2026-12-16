; Instalador do app (Inno Setup 6), compilado pelo packaging/build.ps1.
;
; Nada que já exista no config.py é escrito aqui: nome, versão, AppId, executáveis, mutex
; e caminhos chegam por /D do build.ps1. Para compilar à mão, passe os mesmos /D.
;
; Instalação por usuário, sem administrador, em {localappdata}\Programs\<APP_NAME>;
; o assistente oferece instalar para todos (o que pede administrador).
;
; O instalador sai em partes (DiskSpanning): o .exe e os arquivos -1.bin, -2.bin..., que
; precisam ficar na mesma pasta. O GitHub aceita no máximo 2 GiB por arquivo numa Release.

#ifndef AppId
  #error Defina /DAppId (o build.ps1 passa todos os valores).
#endif
#ifndef AppName
  #error Defina /DAppName (o build.ps1 passa todos os valores).
#endif
#ifndef AppVersion
  #error Defina /DAppVersion (o build.ps1 passa todos os valores).
#endif
#ifndef GuiExe
  #error Defina /DGuiExe (o build.ps1 passa todos os valores).
#endif
#ifndef CliName
  #error Defina /DCliName (o build.ps1 passa todos os valores).
#endif
#ifndef AppMutex
  #error Defina /DAppMutex (o build.ps1 passa todos os valores).
#endif
#ifndef SourceDir
  #error Defina /DSourceDir (o build.ps1 passa todos os valores).
#endif
#ifndef LicenseFile
  #error Defina /DLicenseFile (o build.ps1 passa todos os valores).
#endif
#ifndef IconFile
  #error Defina /DIconFile (o build.ps1 passa todos os valores).
#endif
#ifndef OutputDir
  #error Defina /DOutputDir (o build.ps1 passa todos os valores).
#endif
#ifndef ReleasesUrl
  #error Defina /DReleasesUrl (o build.ps1 passa todos os valores).
#endif
#ifndef OutputBaseFilename
  #error Defina /DOutputBaseFilename (o build.ps1 passa todos os valores).
#endif

; Tamanho de cada parte: 1900 MiB (abaixo de 1,9 GiB). Só muda em testes do próprio script.
#ifndef SliceBytes
  #define SliceBytes 1992294400
#endif

[Setup]
; {{ é a chave literal do AppId ({GUID}).
AppId={{{#AppId}}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
VersionInfoVersion={#AppVersion}
VersionInfoProductName={#AppName}
VersionInfoProductVersion={#AppVersion}
VersionInfoDescription=Instalador do {#AppName}

; {autopf} = {localappdata}\Programs por usuário, ou Arquivos de Programas para todos.
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
; "dialog": o assistente pergunta; "commandline": /CURRENTUSER e /ALLUSERS (testes).
PrivilegesRequiredOverridesAllowed=dialog commandline
UsedUserAreasWarning=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0

LicenseFile={#LicenseFile}
SetupIconFile={#IconFile}
UninstallDisplayIcon={app}\{#GuiExe}
UninstallDisplayName={#AppName}
WizardStyle=modern

; O app aberto segura esses mutex (gui/app_mutex.py): o instalador pede para fechá-lo.
AppMutex={#AppMutex},Global\{#AppMutex}
CloseApplications=yes
RestartApplications=no
; Avisa o Windows quando o PATH do usuário muda (tarefa "addtopath").
ChangesEnvironment=yes

Compression=lzma2/ultra64
SolidCompression=yes
LZMAUseSeparateProcess=yes
#ifdef LzmaBlockThreads
LZMANumBlockThreads={#LzmaBlockThreads}
#endif
DiskSpanning=yes
DiskSliceSize={#SliceBytes}

OutputDir={#OutputDir}
OutputBaseFilename={#OutputBaseFilename}

[Languages]
Name: "brazilianportuguese"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "addtopath"; Description: "Adicionar a linha de comando ({#CliName}) ao PATH"; GroupDescription: "Linha de comando:"; Flags: unchecked

[InstallDelete]
; Numa atualização, as bibliotecas da versão anterior saem antes de as novas entrarem:
; arquivos que deixaram de existir não ficam misturados com a versão nova.
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\ffmpeg"
Type: filesandordirs; Name: "{app}\llama"
Type: filesandordirs; Name: "{app}\licencas"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#GuiExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#GuiExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#GuiExe}"; Description: "Abrir o {#AppName} agora"; Flags: nowait postinstall skipifsilent

[Code]
const
  EnvironmentKey = 'Environment';
  PathValue = 'Path';
  { Onde o instalador anota a entrada que ele mesmo pôs no PATH (para tirar só ela). }
  AppKey = 'Software\{#AppName}';
  PathEntryValue = 'EntradaNoPath';
  PathCreatedValue = 'PathCriadoPeloInstalador';
  FileAttributeReparsePoint = $400;

{ --- Partes do instalador (.bin) ------------------------------------------------------- }

{ Sem uma das partes, o Inno só reclamaria no meio da cópia, pedindo um "disco" (e, em
  modo silencioso, ficaria parado nessa janela). Aqui a conferência vem antes de tudo: toda
  parte cheia é seguida por outra. O .exe conta no tamanho da primeira. }
function InitializeSetup: Boolean;
var
  BaseName, SliceName, Message: String;
  Slice: Integer;
  Size, ExeSize: Int64;
begin
  Result := True;
  if not FileSize64(ExpandConstant('{srcexe}'), ExeSize) then
    ExeSize := 0;
  BaseName := ChangeFileExt(ExtractFileName(ExpandConstant('{srcexe}')), '');
  Slice := 1;
  repeat
    SliceName := BaseName + '-' + IntToStr(Slice) + '.bin';
    if not FileSize64(ExpandConstant('{src}\') + SliceName, Size) then begin
      Message := 'Falta um arquivo do instalador: ' + SliceName + #13#10#13#10 +
        'Baixe todos os arquivos desta versão (o .exe e os .bin), deixe-os na mesma pasta, ' +
        'sem mudar os nomes, e abra o instalador de novo.' + #13#10#13#10 +
        '{#ReleasesUrl}';
      SuppressibleMsgBox(Message, mbCriticalError, MB_OK, IDOK);
      Result := False;
      Exit;
    end;
    if Slice = 1 then
      Size := Size + ExeSize;
    Slice := Slice + 1;
  until Size < {#SliceBytes} - 65536;
end;

{ --- PATH do usuário ------------------------------------------------------------------- }

function PathHasEntry(Path, Entry: String): Boolean;
begin
  Result := Pos(';' + Uppercase(Entry) + ';', ';' + Uppercase(Path) + ';') > 0;
end;

function EndsWithText(Text, Suffix: String): Boolean;
begin
  Result := (Length(Text) >= Length(Suffix)) and
    (CompareText(Copy(Text, Length(Text) - Length(Suffix) + 1, Length(Suffix)), Suffix) = 0);
end;

{ Tira a entrada do PATH. No caso comum (ela é a última, como o instalador a pôs), o
  PATH volta exatamente ao que era antes. }
function WithoutPathEntry(Path, Entry: String): String;
var
  Rest, Item: String;
  Separator: Integer;
begin
  if CompareText(Path, Entry) = 0 then
    Result := ''
  else if EndsWithText(Path, ';' + Entry) then
    Result := Copy(Path, 1, Length(Path) - Length(Entry) - 1)
  else begin
    Result := '';
    Rest := Path;
    while Rest <> '' do begin
      Separator := Pos(';', Rest);
      if Separator = 0 then begin
        Item := Rest;
        Rest := '';
      end else begin
        Item := Copy(Rest, 1, Separator - 1);
        Delete(Rest, 1, Separator);
      end;
      if (Item <> '') and (CompareText(Item, Entry) <> 0) then begin
        if Result <> '' then
          Result := Result + ';';
        Result := Result + Item;
      end;
    end;
  end;
end;

procedure AddToUserPath(Entry: String);
var
  Path: String;
  Existed: Boolean;
begin
  Existed := RegQueryStringValue(HKCU, EnvironmentKey, PathValue, Path);
  if not Existed then
    Path := '';
  if PathHasEntry(Path, Entry) then
    Exit; { já estava (posta pelo usuário ou por esta instalação): não é anotada de novo }
  { Sempre ';' + entrada no fim (mesmo se o PATH já termina em ';'): tirar ';' + entrada
    devolve o PATH exatamente como era. }
  if Path <> '' then
    Path := Path + ';';
  Path := Path + Entry;
  if RegWriteExpandStringValue(HKCU, EnvironmentKey, PathValue, Path) then begin
    RegWriteStringValue(HKCU, AppKey, PathEntryValue, Entry);
    if not Existed then
      RegWriteStringValue(HKCU, AppKey, PathCreatedValue, '1');
  end;
end;

procedure RemoveFromUserPath;
var
  Entry, Path, Created: String;
begin
  if not RegQueryStringValue(HKCU, AppKey, PathEntryValue, Entry) then
    Exit; { o instalador não pôs nada no PATH }
  if RegQueryStringValue(HKCU, EnvironmentKey, PathValue, Path) then begin
    Path := WithoutPathEntry(Path, Entry);
    if (Path = '') and RegQueryStringValue(HKCU, AppKey, PathCreatedValue, Created) then
      RegDeleteValue(HKCU, EnvironmentKey, PathValue)
    else
      RegWriteExpandStringValue(HKCU, EnvironmentKey, PathValue, Path);
  end;
  RegDeleteValue(HKCU, AppKey, PathEntryValue);
  RegDeleteValue(HKCU, AppKey, PathCreatedValue);
  RegDeleteKeyIfEmpty(HKCU, AppKey);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then begin
    if WizardIsTaskSelected('addtopath') then
      AddToUserPath(ExpandConstant('{app}'))
    else
      RemoveFromUserPath; { atualização em que a opção foi desmarcada }
  end;
end;

{ --- Dados do usuário (modelos, glossários, preferências e logs) ---------------------------------- }

function UserDataDir: String;
begin
  Result := ExpandConstant('{localappdata}\{#AppName}');
end;

function FolderSize(Dir: String): Extended;
var
  Found: TFindRec;
begin
  Result := 0;
  if FindFirst(Dir + '\*', Found) then
    try
      repeat
        if (Found.Name <> '.') and (Found.Name <> '..') then begin
          if (Found.Attributes and FILE_ATTRIBUTE_DIRECTORY) <> 0 then begin
            if (Found.Attributes and FileAttributeReparsePoint) = 0 then
              Result := Result + FolderSize(Dir + '\' + Found.Name);
          end else
            Result := Result + Found.SizeHigh * 4294967296.0 + Found.SizeLow;
        end;
      until not FindNext(Found);
    finally
      FindClose(Found);
    end;
end;

function FormatSize(Bytes: Extended): String;
begin
  if Bytes >= 1000000000.0 then
    Result := Format('%.1f GB', [Bytes / 1000000000.0])
  else if Bytes >= 1000000.0 then
    Result := Format('%.0f MB', [Bytes / 1000000.0])
  else
    Result := Format('%.0f KB', [Bytes / 1000.0]);
  StringChangeEx(Result, '.', ',', True);
end;

procedure AskToRemoveUserData;
var
  Dir, Question: String;
begin
  Dir := UserDataDir;
  if not DirExists(Dir) then
    Exit;
  Question := 'Remover também os modelos baixados, os glossários, as preferências e os logs?' + #13#10#13#10 +
    'Ocupam cerca de ' + FormatSize(FolderSize(Dir)) + ' em:' + #13#10 + Dir + #13#10#13#10 +
    'Se você for instalar de novo, mantê-los evita baixar os modelos outra vez.';
  if MsgBox(Question, mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
    if not DelTree(Dir, True, True, True) then
      MsgBox('Não foi possível remover tudo em:' + #13#10 + Dir, mbError, MB_OK);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
    RemoveFromUserPath;
  { Na desinstalação silenciosa os dados nunca são apagados. }
  if (CurUninstallStep = usPostUninstall) and not UninstallSilent then
    AskToRemoveUserData;
end;
