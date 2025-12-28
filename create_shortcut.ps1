# PowerShell script to create desktop shortcut with icon
# Run this as Administrator in PowerShell

# Define paths
$desktopPath = [Environment]::GetFolderPath("Desktop")
$batFilePath = "C:\Users\manis\Desktop\marelli_before_final project07082025\marelli_before_final project\start_django.bat"
$shortcutPath = "$desktopPath\Renata AI.lnk"
$iconPath = "C:\Users\manis\Desktop\marelli_before_final project07082025\marelli_before_final project\logo\renata.ico"

# Create shortcut
$WScriptShell = New-Object -ComObject WScript.Shell
$Shortcut = $WScriptShell.CreateShortcut($shortcutPath)
$Shortcut.TargetPath = $batFilePath
$Shortcut.WorkingDirectory = "C:\Users\manis\Desktop\marelli_before_final project07082025\marelli_before_final project"
$Shortcut.Description = "Start Django Development Server"
$Shortcut.WindowStyle = 1 # Normal window

# Set icon if it exists
if (Test-Path $iconPath) {
    $Shortcut.IconLocation = $iconPath
    Write-Host "Using custom icon: $iconPath" -ForegroundColor Green
} else {
    # Use default system icon
    $Shortcut.IconLocation = "C:\Windows\System32\shell32.dll,25" # Generic application icon
    Write-Host "Custom icon not found. Using default system icon." -ForegroundColor Yellow
}

$Shortcut.Save()

Write-Host "Desktop shortcut created successfully!" -ForegroundColor Green
Write-Host "Shortcut location: $shortcutPath" -ForegroundColor Yellow