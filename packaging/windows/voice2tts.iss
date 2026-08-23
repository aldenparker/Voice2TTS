; Voice2TTS, for Inno Setup 6.
;
; One installer. There is no CPU and CUDA variant to choose between: the binary
; loads the CUDA runtime libraries if they are there and runs on the processor
; if they are not, so the question a 0.7 user was asked at download time -- one
; they had no way to answer -- does not exist any more.
;
; Built by .github/workflows/release.yml (and, without publishing, by
; package.yml on every push), or by hand:
;
;     ISCC.exe /DVersion=0.8.0 packaging\windows\voice2tts.iss
;
; # What is deliberately not here
;
; No models, no voices, and no ONNX Runtime. Those are fetched on the first run
; -- see crates/engine/src/firstrun.rs -- because bundling them would put a
; gigabyte in the installer and pin everybody to one language.
;
; # What absolutely must be here
;
; espeak-ng-data. espeak-ng is compiled into the binary; its twelve megabytes of
; pronunciation dictionaries are not, and without them the app cannot say a
; single word -- it fails with "Error processing file ...\phontab" at the first
; utterance. This was found by running a release build that had it staged
; incompletely; see crates/models/src/espeak.rs.
;
; # Per-user, not per-machine
;
; PrivilegesRequired=lowest, so installing needs no administrator. Voice2TTS
; writes to its own data directory and registers its own autostart entry; there
; is nothing in it that belongs to the machine rather than to the person using
; it, and asking for elevation would be asking for trust it does not need.
;
; # Upgrading over 0.7
;
; 0.7 was a Python program, and its in-app updater offers the newest release
; that carries a .exe and a .sha256 -- which is this one. So this installer is
; written to land on top of a 0.7 install and leave exactly one program:
;
; - The AppId is 0.7's. Inno treats a matching AppId as an upgrade: one entry in
;   Programs and Features, the previous directory reused. A new AppId would have
;   produced a second entry whose files sat in the same folder as the first.
; - [InstallDelete] removes 0.7's program files, shortcuts and data BY NAME, on
;   every install. Every path it names is something only 0.7 wrote, so the
;   list is safe to run again on 0.8.1 and 0.9.0 -- nothing of 0.8's is ever on
;   it. 0.8 keeps its data under %LOCALAPPDATA%\Voice2TTS\data, a sibling of
;   0.7's caches, for precisely this reason (crates/engine/src/places.rs).
;   This is the fresh start: 0.8 reads nothing 0.7 wrote, so leaving it would
;   only be leaving it.
; - 0.7's updater runs this installer with /SILENT /SUPPRESSMSGBOXES /NORESTART
;   /relaunch=1 and quits. The [Run] entry checked by ShouldRelaunch starts the
;   new app afterwards -- visibly, not in the tray, because the first thing it
;   will say is that it needs its models, and that is worth seeing.
; - 0.7's "run at sign-in" value under HKCU\...\Run pointed at a file this
;   install deletes. It is removed if it is 0.7's, and left alone if 0.8's own
;   setting wrote it (RunValueIsLegacy).
;
; There is no "start at sign-in" task here. The app's own setting owns that
; (crates/ui/src/startup.rs); an installer writing a Startup-folder shortcut
; beside it was two mechanisms that could disagree.

#ifndef Version
  #define Version "0.0.0"
#endif
#define AppName "Voice2TTS"
#define Publisher "Alden Parker"
#define Url "https://github.com/aldenparker/Voice2TTS"
#define Binary "voice2tts.exe"

[Setup]
; 0.7's AppId, on purpose -- see "Upgrading over 0.7" above.
AppId={{7B3C9F1E-4A2D-4E7B-9C51-2F8E6D4A1B93}
AppName={#AppName}
AppVersion={#Version}
AppVerName={#AppName} {#Version}
AppPublisher={#Publisher}
AppPublisherURL={#Url}
AppSupportURL={#Url}/issues
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
UsePreviousAppDir=yes
UsePreviousGroup=yes
LicenseFile=..\..\LICENSE.txt
OutputDir=..\..\dist
OutputBaseFilename=Voice2TTS-{#Version}-setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
SetupIconFile=..\..\crates\ui\ui\art\tray.ico
UninstallDisplayIcon={app}\{#Binary}
; The app is a tray program and is usually running during an update -- and on
; the first upgrade the running program is 0.7, holding .pyd files open.
; Restart Manager closes it so the files can be replaced; RestartApplications
; is off because ShouldRelaunch below does the one relaunch that is wanted.
CloseApplications=yes
CloseApplicationsFilter=*.exe,*.dll,*.pyd
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"

[InstallDelete]
; 0.7's program files. PyInstaller's tree; a Rust binary has none of these.
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\__pycache__"
Type: files; Name: "{app}\Voice2TTS.exe"
Type: files; Name: "{app}\Voice2TTS-console.exe"
; 0.7's shortcuts that 0.8 does not make. The plain "{group}\Voice2TTS" and the
; desktop one are rewritten by [Icons] to point at the new binary.
Type: files; Name: "{group}\Voice2TTS (console).lnk"
Type: files; Name: "{group}\Uninstall Voice2TTS.lnk"
Type: files; Name: "{userstartup}\Voice2TTS.lnk"
; 0.7's settings, log and downloaded voices (%APPDATA%\Voice2TTS). 0.8 keeps
; nothing there, so when these are gone the directory is empty and goes too.
Type: files; Name: "{userappdata}\Voice2TTS\config.toml"
Type: files; Name: "{userappdata}\Voice2TTS\config.toml.tmp"
Type: files; Name: "{userappdata}\Voice2TTS\config.toml.unreadable"
Type: files; Name: "{userappdata}\Voice2TTS\voice2tts.log"
Type: files; Name: "{userappdata}\Voice2TTS\voice2tts.log.1"
Type: files; Name: "{userappdata}\Voice2TTS\voice2tts.log.2"
Type: filesandordirs; Name: "{userappdata}\Voice2TTS\voices"
Type: dirifempty; Name: "{userappdata}\Voice2TTS"
; 0.7's caches (%LOCALAPPDATA%\Voice2TTS\<name>): Whisper weights, the GPU pack,
; the Japanese pack, translation models, downloaded installers, voice samples
; and the Voice Studio's Python. 0.8's own tree is the sibling "data" directory
; and is deliberately NOT on this list.
Type: filesandordirs; Name: "{localappdata}\Voice2TTS\whisper"
Type: filesandordirs; Name: "{localappdata}\Voice2TTS\cuda"
Type: filesandordirs; Name: "{localappdata}\Voice2TTS\japanese"
Type: filesandordirs; Name: "{localappdata}\Voice2TTS\translate"
Type: filesandordirs; Name: "{localappdata}\Voice2TTS\updates"
Type: filesandordirs; Name: "{localappdata}\Voice2TTS\samples"
Type: filesandordirs; Name: "{localappdata}\Voice2TTS\studio"

[Files]
Source: "..\..\dist\{#Binary}"; DestDir: "{app}"; Flags: ignoreversion
; Anything the build left beside the binary. Today that is nothing: ONNX
; Runtime is fetched on the first run, and the static CRT and static OpenMP
; mean no runtime DLL is needed. Kept so that a future dependency that does
; ship one is picked up rather than silently missing.
Source: "..\..\dist\*.dll"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\..\dist\espeak-ng-data\*"; DestDir: "{app}\espeak-ng-data"; \
    Flags: ignoreversion recursesubdirs createallsubdirs
; The GPL asks that the licence accompany the program, not only the wizard.
Source: "..\..\LICENSE.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\COPYING"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#Binary}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#Binary}"; Tasks: desktopicon

[Registry]
; 0.7's run-at-sign-in entry, removed only if it is 0.7's -- see the check.
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; \
    ValueName: "Voice2TTS"; Flags: deletevalue; Check: RunValueIsLegacy

[Run]
Filename: "{app}\{#Binary}"; Description: "Start {#AppName}"; Flags: nowait postinstall skipifsilent
; A silent in-app update -- 0.7's updater passes /relaunch=1 -- would otherwise
; end with the app closed. Started visibly: see "Upgrading over 0.7".
Filename: "{app}\{#Binary}"; Flags: nowait; Check: ShouldRelaunch

[UninstallDelete]
; `voice2tts cuda --get` puts NVIDIA's runtime DLLs beside the binary, and
; Inno does not track what it did not install.
Type: files; Name: "{app}\*.dll"
; The rotating log. Settings, voices and models are asked about -- see
; CurUninstallStepChanged -- because a reinstall should not cost a gigabyte of
; downloads unless that is what was wanted.
Type: filesandordirs; Name: "{localappdata}\Voice2TTS\data\logs"

[Code]
// True when an in-app updater launched this installer with /relaunch=1.
function ShouldRelaunch: Boolean;
begin
  Result := ExpandConstant('{param:relaunch|0}') = '1';
end;

// 0.7 wrote a quoted path to Voice2TTS.exe and nothing else. 0.8's own
// setting (auto-launch, crates/ui/src/startup.rs) writes
// "<path>\voice2tts.exe --hidden", so the suffix is the tell: anything under
// this name that does not end in "--hidden" is 0.7's, and points at a file
// this install is deleting.
function RunValueIsLegacy: Boolean;
var
  Found: String;
begin
  Result := False;
  if RegQueryStringValue(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Run',
                         'Voice2TTS', Found) then
    Result := (Length(Found) < 8) or
              (Copy(Found, Length(Found) - 7, 8) <> '--hidden');
end;

// Asked once, never silently, and the default is to keep: a reinstall should
// not cost a gigabyte of models unless that is what was wanted.
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  DataDir: String;
begin
  if (CurUninstallStep = usPostUninstall) and not UninstallSilent then
  begin
    DataDir := ExpandConstant('{localappdata}\Voice2TTS\data');
    if DirExists(DataDir) then
      if MsgBox('Also delete your settings, voices and downloaded models?' + #13#10 + #13#10
                + DataDir + #13#10 + #13#10
                + 'Choose No to keep them for a later reinstall.',
                mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
        DelTree(DataDir, True, True, True);
  end;
end;
