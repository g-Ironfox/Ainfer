param(
  [string]$ScalarExe = "$PSScriptRoot\..\build\ainfer-q6scalar.exe",
  [string]$SimdExe = "$PSScriptRoot\..\build\ainfer.exe",
  [string]$Model = "$PSScriptRoot\..\Nanbeige4.3-3B-Uncensored-Q4_K_M.gguf",
  [string]$Out = "$PSScriptRoot\..\build\q6-unpack-full.csv",
  [int[]]$ThreadCounts = @(1,2,4,8,16),
  [int]$Repeats = 5,
  [int]$MaxTokens = 8
)
$ErrorActionPreference = 'Stop'
$scalar = (Resolve-Path $ScalarExe).Path
$simd = (Resolve-Path $SimdExe).Path
$modelPath = (Resolve-Path $Model).Path
$cases = @()
foreach ($threadCount in $ThreadCounts) {
  foreach ($variant in @('scalar','simd')) {
    foreach ($rep in 1..$Repeats) {
      $cases += [pscustomobject]@{ variant=[string]$variant; thread_count=[int]$threadCount; repeat=[int]$rep }
    }
  }
}
$cases = $cases | Sort-Object { Get-Random }
$rows = @()
foreach ($case in $cases) {
  $exe = if ($case.variant -eq 'scalar') { $scalar } else { $simd }
  $threadArg = [string]([int]$case.thread_count)
  $arguments = @('--model', $modelPath, '--raw', '--prompt', '1+1=', '--max-tokens', ([string]$MaxTokens), '--ctx', '32', '--threads', $threadArg, '--int8-matvec')
  $psi = [Diagnostics.ProcessStartInfo]::new()
  $psi.FileName = $exe
  $psi.Arguments = (($arguments | ForEach-Object { if ($_ -match '[ ]') { '"' + $_.Replace('"','\"') + '"' } else { $_ } }) -join ' ')
  $psi.RedirectStandardOutput = $true
  $psi.RedirectStandardError = $true
  $psi.UseShellExecute = $false
  $psi.CreateNoWindow = $true
  $p = [Diagnostics.Process]::Start($psi)
  $stdout = $p.StandardOutput.ReadToEnd()
  $stderr = $p.StandardError.ReadToEnd()
  $p.WaitForExit()
  if ($p.ExitCode -ne 0) { throw "failed $($case.variant) threads=$threadArg`: $stderr" }
  $match = [regex]::Match($stderr, 'Decode: ([0-9]+) forward steps in ([0-9.]+) s, ([0-9.]+) tok/s')
  if (!$match.Success) { throw "cannot parse decode result: $stderr" }
  $rows += [pscustomobject]@{
    variant=[string]$case.variant; threads=[int]$case.thread_count; repeat=[int]$case.repeat
    decode_steps=[int]$match.Groups[1].Value
    decode_s=[double]$match.Groups[2].Value
    decode_tok_s=[double]$match.Groups[3].Value
    output=$stdout.Trim()
  }
  Write-Host ("{0} threads={1} repeat={2}: {3} tok/s" -f $case.variant,$threadArg,$case.repeat,$match.Groups[3].Value)
}
$rows | Export-Csv -NoTypeInformation -Encoding UTF8 $Out
$rows | Sort-Object threads,variant,repeat | Format-Table variant,threads,repeat,decode_steps,decode_tok_s,output -AutoSize
Write-Host "CSV: $Out"



