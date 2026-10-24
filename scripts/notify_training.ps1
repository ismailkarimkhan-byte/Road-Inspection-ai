# Watch detector training and show a Windows notification when it completes or stops unexpectedly.
# Runs independently of any chat session. Start it (hidden) with:
#   Start-Process powershell -WindowStyle Hidden -ArgumentList '-ExecutionPolicy','Bypass','-File','scripts\notify_training.ps1'
# Optional: -Test shows one test notification and exits.
param(
    [string]$Run = "models\detector\runs\combined_v1_yolo11n_512_cpu_e20",
    [int]$PollSeconds = 300,
    [switch]$Test
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$runDir = Join-Path $root $Run
$logFile = Join-Path $root "outputs\logs\notify_training.log"

function Show-Toast([string]$Title, [string]$Body) {
    [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
    $xml = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02)
    $texts = $xml.GetElementsByTagName("text")
    $texts.Item(0).AppendChild($xml.CreateTextNode($Title)) | Out-Null
    $texts.Item(1).AppendChild($xml.CreateTextNode($Body)) | Out-Null
    $appId = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe'
    [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($appId).Show([Windows.UI.Notifications.ToastNotification]::new($xml))
}

function Log([string]$Msg) { Add-Content -Path $logFile -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $Msg" }

if ($Test) { Show-Toast "Road Inspection AI" "Test notification: training alerts are working."; exit 0 }

$total = [int]((Get-Content (Join-Path $runDir "args.yaml") | Select-String '^epochs:').ToString().Split(':')[1].Trim())
Log "Watcher started for $Run ($total epochs)"
$missedChecks = 0
while ($true) {
    $csv = Join-Path $runDir "results.csv"
    $done = if (Test-Path $csv) { (Get-Content $csv | Measure-Object -Line).Lines - 1 } else { 0 }
    if ($done -ge $total) {
        Show-Toast "Road Inspection AI: training complete" "All $total epochs finished. Open Claude and say: training is done."
        Log "Complete ($done/$total)"; break
    }
    $running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*train_detector.py*" }
    if (-not $running) {
        $missedChecks++
        if ($missedChecks -ge 2) {   # two checks in a row, to avoid a false alarm during start-up/resume
            Show-Toast "Road Inspection AI: training stopped" "Stopped at $done/$total epochs. Run scripts\training_status.py to resume."
            Log "Stopped unexpectedly at $done/$total"; break
        }
    } else { $missedChecks = 0 }
    Start-Sleep -Seconds $PollSeconds
}
