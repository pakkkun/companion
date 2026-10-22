# Тёплый работник зрения: читает текст с картинок.
#
# Движок Windows OCR (Windows.Media.Ocr) поднимается в PowerShell примерно
# четверть секунды — и столько же он стоит на КАЖДЫЙ вызов, если запускать
# скрипт заново. Работник живёт в фоне и отвечает по трубе: движок поднят
# один раз, а каждый кадр читается за десятые доли секунды.
#
# Протокол: команда построчно в stdin, ответ построчно в stdout, в конце
# ответа — метка ###END###. Команды:
#   OCR <путь к png>   — прочитать текст с картинки
#   QUIT              — выйти

$ErrorActionPreference = 'Stop'
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

try {
    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null
    [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null
    [Windows.Storage.StorageFile, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null

    # В PowerShell 5.1 у WinRT-методов нет вызова Await: достаём его через
    # расширения System.Runtime.WindowsRuntime.
    $asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]

    function Await($operation, $type) {
        $method = $asTaskGeneric.MakeGenericMethod($type)
        $task = $method.Invoke($null, @($operation))
        $task.Wait(-1) | Out-Null
        $task.Result
    }

    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
    if ($null -eq $engine) {
        Write-Output "NO_ENGINE"
        Write-Output "###END###"
        exit 0
    }
    Write-Output "READY"

    while ($true) {
        $line = [Console]::In.ReadLine()
        if ($null -eq $line) { break }
        $command = $line.Trim()
        if ($command -eq 'QUIT') { break }
        if ($command.StartsWith('OCR ')) {
            $target = $command.Substring(4).Trim()
            try {
                $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($target)) ([Windows.Storage.StorageFile])
                $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
                try {
                    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
                    $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
                    try {
                        $result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
                        foreach ($ocrLine in $result.Lines) { Write-Output $ocrLine.Text }
                    } finally {
                        if ($null -ne $bitmap) { $bitmap.Dispose() }
                    }
                } finally {
                    if ($null -ne $stream) { $stream.Dispose() }
                }
            } catch {
                Write-Output ("ERROR: " + $_.Exception.Message)
            }
        }
        Write-Output "###END###"
    }
} catch {
    Write-Output ("ERROR: " + $_.Exception.Message)
    Write-Output "###END###"
    exit 1
}
