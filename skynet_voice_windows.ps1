$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]
$null = [Windows.Media.SpeechSynthesis.SpeechSynthesisStream, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]
$inputData = [Console]::In.ReadToEnd() | ConvertFrom-Json
$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
try {
    $available = @([Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices |
        Where-Object { $_.Language -eq 'ru-RU' })
    if ($inputData.mode -eq 'list') {
        $names = [string[]]@($available | ForEach-Object { $_.DisplayName })
        [Console]::WriteLine((ConvertTo-Json -InputObject $names -Compress))
        exit
    }
    $chosen = $available | Where-Object { $_.DisplayName -eq $inputData.voice } | Select-Object -First 1
    if (-not $chosen) { $chosen = $available | Select-Object -First 1 }
    if (-not $chosen) { throw 'No Russian system voice' }
    $synth.Voice = $chosen
    $asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
    } | Select-Object -First 1
    $operation = $synth.SynthesizeTextToStreamAsync([string]$inputData.text)
    $task = $asTask.MakeGenericMethod([Windows.Media.SpeechSynthesis.SpeechSynthesisStream]).Invoke($null, @($operation))
    $task.Wait()
    $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($task.Result)
    $buffer = New-Object System.IO.MemoryStream
    try {
        $stream.CopyTo($buffer)
        [Console]::WriteLine([Convert]::ToBase64String($buffer.ToArray()))
    } finally {
        $stream.Dispose()
        $buffer.Dispose()
    }
} finally {
    $synth.Dispose()
}
