param(
  [string]$Exe = "$PSScriptRoot\..\build\ainfer.exe",
  [string]$Model = "$PSScriptRoot\..\Nanbeige4.3-3B-Uncensored-Q4_K_M.gguf",
  [string]$Out = "$PSScriptRoot\..\build\roofline-benchmark.csv",
  [int[]]$Threads = @(1,2,4,8,16),
  [int]$Repeats = 1,
  [int]$MaxTokens = 8,
  [string[]]$Modes = @('fp32','int8')
)
$ErrorActionPreference = 'Stop'
$rows = @()
function Run-One([string]$mode, [int]$threads, [int]$repeat) {
  $psi = [Diagnostics.ProcessStartInfo]::new()
  $psi.FileName = (Resolve-Path $Exe).Path
  $args = @('--model',(Resolve-Path $Model).Path,'--raw','--prompt','1+1=','--max-tokens',"$MaxTokens",'--ctx','32','--threads',"$threads")
  if ($mode -eq 'int8') { $args += '--int8-matvec' }
  $psi.Arguments = (($args | ForEach-Object { if ($_ -match '[ ]') { '"' + $_.Replace('"','\"') + '"' } else { $_ } }) -join ' ')
  $psi.RedirectStandardOutput = $true; $psi.RedirectStandardError = $true; $psi.UseShellExecute = $false; $psi.CreateNoWindow = $true
  $sw = [Diagnostics.Stopwatch]::StartNew(); $p = [Diagnostics.Process]::Start($psi)
  $stdout = $p.StandardOutput.ReadToEnd(); $stderr = $p.StandardError.ReadToEnd(); $p.WaitForExit(); $sw.Stop()
  if ($p.ExitCode -ne 0) { throw "failed mode=${mode} threads=${threads}: $stderr" }
  $prompt = [regex]::Match($stderr, 'Prompt: ([0-9]+) tokens, ([0-9.]+) tok/s')
  $decode = [regex]::Match($stderr, 'Decode: ([0-9]+) forward steps in ([0-9.]+) s, ([0-9.]+) tok/s')
  if (!$prompt.Success -or !$decode.Success) { throw "cannot parse output: $stderr" }
  [pscustomobject]@{
    mode=$mode; threads=$threads; repeat=$repeat; wall_s=$sw.Elapsed.TotalSeconds
    prompt_tokens=[int]$prompt.Groups[1].Value; prompt_tok_s=[double]$prompt.Groups[2].Value
    decode_steps=[int]$decode.Groups[1].Value; decode_s=[double]$decode.Groups[2].Value
    decode_tok_s=[double]$decode.Groups[3].Value; output=($stdout.Trim())
  }
}
foreach ($mode in $Modes) {
  foreach ($t in $Threads) {
    foreach ($r in 1..$Repeats) {
      Write-Host "running $mode threads=$t repeat=$r"
      $rows += Run-One $mode $t $r
    }
  }
}
$rows | Export-Csv -NoTypeInformation -Encoding UTF8 $Out
$rows | Format-Table mode,threads,wall_s,prompt_tok_s,decode_tok_s,output


