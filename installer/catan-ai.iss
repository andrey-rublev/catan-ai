; The Windows installer. GitHub builds it from dist\Catan AI (see .github/workflows/setup.yml).
; It needs no administrator: the app goes in the user's own programs folder. Games and settings stay in
; %LOCALAPPDATA%\Catan AI, also after an update or when it is uninstalled.

#ifndef Version
  #define Version "0.0.0"
#endif
#define Name "Catan AI"

[Setup]
AppId={{5B0F2C1E-93D7-4F0A-8E57-1D6C3A9B7E42}
AppName={#Name}
AppVersion={#Version}
AppVerName={#Name} {#Version}
AppPublisherURL=https://github.com/andrey-rublev/catan-ai
AppSupportURL=https://github.com/andrey-rublev/catan-ai/issues
; The app holds this name while it is open, so Setup asks to close it first.
AppMutex=Tidehold-desktop
DefaultDirName={localappdata}\Programs\{#Name}
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=Output
OutputBaseFilename=Catan-AI-Setup
SetupIconFile=..\catan\desktop.ico
UninstallDisplayIcon={app}\{#Name}.exe
UninstallDisplayName={#Name}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763

[Tasks]
Name: "desktopicon"; Description: "Put an icon on my desktop"

[InstallDelete]
; What the last version had and this one may not.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\Catan AI\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\{#Name}"; Filename: "{app}\{#Name}.exe"; Comment: "Play Catan against the AI"
Name: "{autodesktop}\{#Name}"; Filename: "{app}\{#Name}.exe"; Comment: "Play Catan against the AI"; Tasks: desktopicon

[Run]
Filename: "{app}\{#Name}.exe"; Description: "Open {#Name}"; Flags: postinstall nowait skipifsilent
