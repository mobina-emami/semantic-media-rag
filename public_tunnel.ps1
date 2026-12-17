# Opens a temporary public address for the search API (Cloudflare Quick Tunnel),
# so others can search on https://mobina-emami.github.io/shahnameh/ while this laptop is on.
# Only read-only endpoints are reachable through it, max PUBLIC_RATE_PER_MIN questions per minute per visitor
# (site_bridge.py). Audio/book pages are not shared unless SHARE_MEDIA_PUBLIC=1 in .env.
# The address changes every time; share the printed link. Stop with Ctrl+C (closing the window also stops it).
#   powershell -ExecutionPolicy Bypass -File public_tunnel.ps1
$ErrorActionPreference = "Stop"
$exe = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
if (-not $exe) { $exe = "C:\Program Files (x86)\cloudflared\cloudflared.exe" }
$site = "https://mobina-emami.github.io/shahnameh/search/"
$log = Join-Path $PSScriptRoot "data\tunnel.log"
$out = Join-Path $PSScriptRoot "data\public_link.txt"

try { Invoke-WebRequest http://127.0.0.1:8000/site/ping -UseBasicParsing -TimeoutSec 5 | Out-Null }
catch { Write-Host "Start the search server first: python -m uvicorn api:app --port 8000" -ForegroundColor Red; exit 1 }

if (Test-Path $log) { Remove-Item $log }
$p = Start-Process -FilePath $exe -ArgumentList "tunnel", "--no-autoupdate", "--protocol", "http2", "--url", "http://127.0.0.1:8000", "--logfile", $log -NoNewWindow -PassThru
try {
  $url = $null
  for ($i = 0; $i -lt 60 -and -not $url; $i++) {
    Start-Sleep 1
    if (Test-Path $log) { $m = Select-String -Path $log -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' | Select-Object -First 1; if ($m) { $url = $m.Matches[0].Value } }
  }
  if (-not $url) { throw "No tunnel address after 60 s; see $log" }
  $ok = $false
  for ($i = 0; $i -lt 90 -and -not $ok; $i++) {
    Start-Sleep 1
    $ok = [bool](Select-String -Path $log -Pattern 'Registered tunnel connection' -Quiet)
  }
  if (-not $ok) { throw "Tunnel could not connect to Cloudflare (network blocked?); see $log" }
  $link = "$site`?api=$url"
  Set-Content -Path $out -Value $link -Encoding utf8
  Write-Host "`nPublic search link (share this):" -ForegroundColor Green
  Write-Host $link
  Write-Host "`nAPI address: $url   (saved in data\public_link.txt)"
  Write-Host "Keep this window open. Ctrl+C stops public access."
  Wait-Process -Id $p.Id
} finally {
  if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force }
  if (Test-Path $out) { Remove-Item $out }
}
