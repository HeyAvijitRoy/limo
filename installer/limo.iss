; limo.iss
; Inno Setup Compiler Script for LIMO

#define LimoVersion "1.4.0"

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
LicenseFile=license.txt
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

[Icons]
Name: "{group}\LIMO"; Filename: "{app}\LIMO.exe"; WorkingDir: "{app}"; IconFilename: "{app}\logo.ico"; AppUserModelID: "com.avijitroy.limo"
Name: "{autodesktop}\LIMO"; Filename: "{app}\LIMO.exe"; WorkingDir: "{app}"; IconFilename: "{app}\logo.ico"; AppUserModelID: "com.avijitroy.limo"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: none; ValueName: "LIMO"; Flags: dontcreatekey uninsdeletevalue

[Code]
var
  LaunchLimoButton: TNewButton;

procedure LaunchLimo(Sender: TObject);
var
  ErrorCode: Integer;
begin
  if not ExecAsOriginalUser(ExpandConstant('{app}\LIMO.exe'), '',
    ExpandConstant('{app}'), SW_SHOWNORMAL, ewNoWait, ErrorCode) then
  begin
    MsgBox('Could not launch LIMO.' + #13#10 + SysErrorMessage(ErrorCode), mbError, MB_OK);
    Exit;
  end;
  WizardForm.NextButton.OnClick(WizardForm.NextButton);
end;

procedure InitializeWizard;
begin
  LaunchLimoButton := TNewButton.Create(WizardForm);
  LaunchLimoButton.Parent := WizardForm;
  LaunchLimoButton.Caption := '&Launch LIMO';
  LaunchLimoButton.Left := ScaleX(12);
  LaunchLimoButton.Top := WizardForm.NextButton.Top;
  LaunchLimoButton.Width := ScaleX(112);
  LaunchLimoButton.Height := WizardForm.NextButton.Height;
  LaunchLimoButton.Anchors := [akLeft, akBottom];
  LaunchLimoButton.TabOrder := WizardForm.NextButton.TabOrder;
  LaunchLimoButton.Visible := False;
  LaunchLimoButton.OnClick := @LaunchLimo;
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  LaunchLimoButton.Visible := (CurPageID = wpFinished) and
    not WizardSilent and not WizardForm.YesRadio.Visible and
    FileExists(ExpandConstant('{app}\LIMO.exe'));
end;
