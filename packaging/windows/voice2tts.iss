; Voice2TTS, for Inno Setup 6.
;
; One installer. There is no CPU and CUDA variant to choose between: the binary
; loads the CUDA runtime libraries if they are there and runs on the processor
; if they are not, so the question a 0.7 user was asked at download time -- one
; they had no way to answer -- does not exist any more.
;
; Built by .github/workflows/release.yml, or by hand:
;
;     ISCC.exe /DVersion=0.8.0 packaging\windows\voice2tts.iss
;
; # What is deliberately not here
;
; No models, no voices, and no ONNX Runtime. Those are fetched on the first run
; -- see crates/ui/src/firstrun.rs -- because bundling them would put a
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

#ifndef Version
  #define Version "0.0.0"
#endif

#define AppName "Voice2TTS"
#define Publisher "Alden Parker"
#define Url "https://github.com/aldenparker/Voice2TTS"
#define Binary "voice2tts.exe"

[Setup]
AppId={{9C6D2A1E-3B4F-4E7A-9A5D-2F8B1C0E7D43}
AppName={#AppName}
AppVersion={#Version}
AppPublisher={#Publisher}
AppPublisherURL={#Url}
AppSupportURL={#Url}/issues
AppUpdatesURL={#Url}/releases
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
LicenseFile=..\..\LICENSE.txt
OutputDir=..\..\dist
OutputBaseFilename=Voice2TTS-{#Version}-setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
; No administrator. See the note at the top.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; The binary is 150 MB of statically linked engines. Saying so before the
; download starts is politer than a progress bar that stalls.
SetupIconFile=..\..\crates\ui\ui\art\tray.ico
UninstallDisplayIcon={app}\{#Binary}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"
Name: "startup"; Description: "Start Voice2TTS when I log in"; GroupDescription: "Shortcuts:"; Flags: unchecked

[Files]
Source: "..\..\dist\{#Binary}"; DestDir: "{app}"; Flags: ignoreversion
; Anything the build put beside the binary comes too. `ort`'s `copy-dylibs`
; may leave `onnxruntime.dll` there, and a release built with `/openmp` may
; need `vcomp140.dll`; both are optional because neither is guaranteed, and
; the app fetches the runtime itself when it is absent.
Source: "..\..\dist\*.dll"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
; The pronunciation dictionaries. Not optional: without them nothing speaks.
Source: "..\..\dist\espeak-ng-data\*"; DestDir: "{app}\espeak-ng-data"; \
    Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#Binary}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#Binary}"; Tasks: desktopicon
; Started hidden, in the notification area. Somebody who asked for it at login
; wants it listening, not a window in front of whatever they opened their
; machine to do. See `crates/ui/src/startup.rs`.
Name: "{userstartup}\{#AppName}"; Filename: "{app}\{#Binary}"; Parameters: "--hidden"; Tasks: startup

[Run]
Filename: "{app}\{#Binary}"; Description: "Start {#AppName}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; The log directory only. Settings, voices and models are the user's, live in
; their own data directory, and are NOT removed: somebody reinstalling should
; not have to download a gigabyte again, and somebody uninstalling for good can
; delete one folder the app names in its own window.
Type: filesandordirs; Name: "{localappdata}\Voice2TTS\logs"
