Unicode true
Name "Mayek Voice"
OutFile "..\dist\MayekVoice-AI-v0.5.0-Windows-Setup.exe"
InstallDir "$LOCALAPPDATA\Programs\Mayek Voice"
RequestExecutionLevel user
SetCompressor zlib
Page directory
Page instfiles
UninstPage uninstConfirm
UninstPage instfiles
Section
SetOutPath "$INSTDIR"
File /r "..\build\windows\*"
WriteUninstaller "$INSTDIR\Uninstall.exe"
CreateShortCut "$SMPROGRAMS\Mayek Voice.lnk" "$INSTDIR\MayekVoice.exe"
WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\MayekVoice" "DisplayName" "Mayek Voice"
WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\MayekVoice" "UninstallString" '"$INSTDIR\Uninstall.exe"'
SectionEnd
Section "Uninstall"
Delete "$SMPROGRAMS\Mayek Voice.lnk"
!include "remove-generated.nsh"
Delete "$INSTDIR\Uninstall.exe"
RMDir "$INSTDIR"
DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\MayekVoice"
SectionEnd
