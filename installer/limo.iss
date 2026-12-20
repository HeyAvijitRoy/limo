; limo.iss
; Inno Setup Compiler Script for LIMO

#define LimoVersion "1.7.2"

[Setup]
AppId={{D1C083BE-2D12-4AB5-AA04-170BF1AE1CFD}
AppName=Local Intelligent Media Organizer (LIMO)
AppVersion={#LimoVersion}
VersionInfoVersion={#LimoVersion}
AppPublisher=Avijit Roy
AppPublisherURL=https://avijitroy.com
AppSupportURL=https://limo.avijitroy.com
AppUpdatesURL=https://limo.avijitroy.com
DefaultDirName={autopf}\LIMO
DefaultGroupName=LIMO
InfoBeforeFile=setup-notice.txt
OutputDir=.
OutputBaseFilename=LIMO_Setup-{#LimoVersion}
Compression=lzma
SolidCompression=yes
WizardStyle=modern
DisableWelcomePage=no
SetupIconFile=logo.ico
WizardImageFile=wizard.bmp
WizardSmallImageFile=wizard_small.bmp
UninstallDisplayIcon={app}\logo.ico

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "LIMO-{#LimoVersion}.exe"; DestDir: "{app}"; DestName: "LIMO.exe"; Flags: ignoreversion
Source: "logo.ico"; DestDir: "{app}"; Flags: ignoreversion
; build_windows.ps1 stages the notices and license texts next to this script
Source: "LICENSE.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "THIRD-PARTY-NOTICES.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "licenses\*"; DestDir: "{app}\licenses"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\LIMO"; Filename: "{app}\LIMO.exe"; WorkingDir: "{app}"; IconFilename: "{app}\logo.ico"; AppUserModelID: "com.avijitroy.limo"
Name: "{autodesktop}\LIMO"; Filename: "{app}\LIMO.exe"; WorkingDir: "{app}"; IconFilename: "{app}\logo.ico"; AppUserModelID: "com.avijitroy.limo"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: none; ValueName: "LIMO"; Flags: dontcreatekey uninsdeletevalue

[Run]
Filename: "{app}\LIMO.exe"; WorkingDir: "{app}"; Flags: nowait runasoriginaluser skipifdoesntexist; Check: IsInAppUpdate

[Code]
var
  ShortcutPage: TWizardPage;
  DesktopShortcutCheckBox: TNewCheckBox;
  LaunchLimoCheckBox: TNewCheckBox;

function OpenUpdateProcess(Access: LongWord; InheritHandle: Boolean; ProcessID: LongWord): THandle;
  external 'OpenProcess@kernel32.dll stdcall';
function WaitForUpdateProcess(Handle: THandle; Milliseconds: LongWord): LongWord;
  external 'WaitForSingleObject@kernel32.dll stdcall';
function CloseUpdateProcess(Handle: THandle): Boolean;
  external 'CloseHandle@kernel32.dll stdcall';

function UpdateProcessID: Integer;
begin
  Result := StrToIntDef(ExpandConstant('{param:LimoUpdatePid|0}'), 0);
end;

function IsInAppUpdate: Boolean;
begin
  Result := WizardSilent and (UpdateProcessID > 0);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Process: THandle;
begin
  Result := '';
  if not IsInAppUpdate then
    Exit;
  { Wait for the PyInstaller parent to release the old executable. }
  Process := OpenUpdateProcess($00100000, False, UpdateProcessID);
  if Process = 0 then
    Exit; { LIMO already exited. }
  try
    if WaitForUpdateProcess(Process, 30000) <> 0 then
      Result := 'LIMO has not finished closing. Quit LIMO and run the installer again.';
  finally
    CloseUpdateProcess(Process);
  end;
end;

procedure UpdateDesktopShortcut(Sender: TObject);
begin
  if DesktopShortcutCheckBox.Checked then
    WizardSelectTasks('desktopicon')
  else
    WizardSelectTasks('!desktopicon');
end;

procedure InitializeWizard;
begin
  ShortcutPage := CreateCustomPage(wpSelectTasks, 'Desktop Shortcut',
    'Choose whether to add a LIMO shortcut to your desktop.');
  DesktopShortcutCheckBox := TNewCheckBox.Create(ShortcutPage);
  DesktopShortcutCheckBox.Parent := ShortcutPage.Surface;
  DesktopShortcutCheckBox.Caption := ExpandConstant('{cm:CreateDesktopIcon}');
  DesktopShortcutCheckBox.Left := ScaleX(8);
  DesktopShortcutCheckBox.Top := ScaleY(8);
  DesktopShortcutCheckBox.Width := ShortcutPage.SurfaceWidth - ScaleX(16);
  DesktopShortcutCheckBox.Height := ScaleY(24);
  DesktopShortcutCheckBox.Anchors := [akLeft, akTop, akRight];
  DesktopShortcutCheckBox.TabStop := True;
  DesktopShortcutCheckBox.OnClick := @UpdateDesktopShortcut;

  LaunchLimoCheckBox := TNewCheckBox.Create(WizardForm);
  LaunchLimoCheckBox.Parent := WizardForm.FinishedPage;
  LaunchLimoCheckBox.Caption := '&Launch LIMO';
  LaunchLimoCheckBox.Left := WizardForm.FinishedLabel.Left + ScaleX(4);
  LaunchLimoCheckBox.Width := WizardForm.FinishedLabel.Width - ScaleX(4);
  LaunchLimoCheckBox.Height := ScaleY(24);
  LaunchLimoCheckBox.Anchors := [akLeft, akTop, akRight];
  LaunchLimoCheckBox.Checked := True;
  LaunchLimoCheckBox.TabStop := True;
  LaunchLimoCheckBox.Visible := False;
end;

function ShouldSkipPage(PageID: Integer): Boolean;
begin
  { The native checkbox mirrors the task used for command-line installs. }
  Result := (PageID = wpSelectTasks) or ((PageID = ShortcutPage.ID) and WizardSilent);
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if CurPageID = ShortcutPage.ID then
    DesktopShortcutCheckBox.Checked := WizardIsTaskSelected('desktopicon');

  if CurPageID = wpFinished then
  begin
    LaunchLimoCheckBox.Top := WizardForm.FinishedLabel.Top + WizardForm.FinishedLabel.Height;
    LaunchLimoCheckBox.Visible := not WizardSilent and not WizardForm.YesRadio.Visible and
      FileExists(ExpandConstant('{app}\LIMO.exe'));
  end;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  ErrorCode: Integer;
begin
  Result := True;
  if (CurPageID = wpFinished) and not WizardSilent and
    LaunchLimoCheckBox.Visible and LaunchLimoCheckBox.Checked then
  begin
    Result := ExecAsOriginalUser(ExpandConstant('{app}\LIMO.exe'), '',
      ExpandConstant('{app}'), SW_SHOWNORMAL, ewNoWait, ErrorCode);
    if not Result then
      MsgBox('Could not launch LIMO.' + #13#10 + SysErrorMessage(ErrorCode), mbError, MB_OK);
  end;
end;
