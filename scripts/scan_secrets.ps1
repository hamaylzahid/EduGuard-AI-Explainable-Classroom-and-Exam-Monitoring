param([string]$Root = ".")
$patterns = @('(?i)(api[_-]?key|secret[_-]?key|token)\s*=\s*[^\s#]{12,}', 'gsk_[A-Za-z0-9]+', 'AIza[A-Za-z0-9_-]{20,}')
$files = Get-ChildItem -Path $Root -Recurse -File | Where-Object { $_.FullName -notmatch '\\(venv|data|\.git)\\' -and $_.Name -notmatch '^\.env$' }
$hits = foreach ($file in $files) { Select-String -Path $file.FullName -Pattern $patterns -ErrorAction SilentlyContinue }
if ($hits) { $hits | ForEach-Object { "{0}:{1}" -f $_.Path,$_.LineNumber }; exit 1 }
Write-Output "No obvious secrets found in tracked source files."
