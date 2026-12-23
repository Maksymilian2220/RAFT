# Keeps Windows awake until this script is stopped with Ctrl+C.
# This prevents automatic sleep and display timeout; it cannot override a
# physical lid-close action or a forced shutdown.

Add-Type @'
using System;
using System.Runtime.InteropServices;

public static class PowerManagement
{
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint executionState);
}
'@

$continuous = [uint32]0x80000000
$keepAwake = $continuous -bor [uint32]0x00000001 -bor [uint32]0x00000002
$result = [PowerManagement]::SetThreadExecutionState($keepAwake)

if ($result -eq 0) {
    throw "Windows could not enable the keep-awake request."
}

try {
    Write-Host "Keep-awake mode is active. Press Ctrl+C to stop."
    while ($true) {
        Start-Sleep -Seconds 30
    }
}
finally {
    [void][PowerManagement]::SetThreadExecutionState($continuous)
    Write-Host "Keep-awake mode stopped; normal power settings restored."
}
