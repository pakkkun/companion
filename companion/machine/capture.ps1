# Снимок экрана. Вызывается из companion/machine/screen.py.
#
# Снимок нужен, чтобы она могла посмотреть на экран своими глазами, а не
# гадать по заголовку окна. Скрипт ничего не меняет: только читает кадр и
# сохраняет его в файл.
#
# По умолчанию снимок идёт в натуральную величину: уменьшенный снимок
# широкого рабочего стола превращал мелкий текст в кашу, и модель потом
# додумывала его от себя. MaxWidth, если задан, ограничивает ширину.
# Region (-Left -Top -Width -Height) снимает только кусок экрана — так
# окно читается в натуральную величину, даже если рабочий стол широкий.

param(
    [Parameter(Mandatory = $true)][string]$Path,
    [int]$MaxWidth = 0,
    [switch]$Primary,
    [int]$Left = 0,
    [int]$Top = 0,
    [int]$Width = 0,
    [int]$Height = 0
)

$ErrorActionPreference = 'Stop'

# PowerShell — отдельный процесс, и DPI-осознанность Python ему не передаётся.
# Без этого на масштабе 125–150% CopyFromScreen снимает кадр в логических
# пикселях: правый край окна обрезается, а координаты не совпадают с экраном.
$dpiCode = @'
using System;
using System.Runtime.InteropServices;
public static class DpiAwareness {
    [DllImport("user32.dll")]
    public static extern bool SetProcessDpiAwarenessContext(IntPtr value);
    [DllImport("user32.dll")]
    public static extern bool SetProcessDPIAware();
}
'@
try {
    Add-Type -TypeDefinition $dpiCode -ErrorAction Stop
    try {
        [DpiAwareness]::SetProcessDpiAwarenessContext([IntPtr](-4)) | Out-Null
    } catch {
        [DpiAwareness]::SetProcessDPIAware() | Out-Null
    }
} catch {
    # Старая Windows: пусть снимает как умеет, но не падает до снимка.
}

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

if ($Width -gt 0 -and $Height -gt 0) {
    $bounds = New-Object System.Drawing.Rectangle $Left, $Top, $Width, $Height
} elseif ($Primary) {
    $bounds = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
} else {
    $bounds = [System.Windows.Forms.SystemInformation]::VirtualScreen
}

if ($bounds.Width -le 0 -or $bounds.Height -le 0) {
    throw 'Экран недоступен'
}

$bitmap = New-Object System.Drawing.Bitmap $bounds.Width, $bounds.Height
$graphics = [System.Drawing.Graphics]::FromImage($bitmap)
# Пишем во временный файл и переименовываем: недописанный снимок не должен
# попасть туда, откуда его уже читают. Своё имя на процесс — чтобы два
# одновременных снимка не мешали друг другу.
$temp = "$Path.$PID.tmp"
try {
    $graphics.CopyFromScreen($bounds.Location, [System.Drawing.Point]::Empty, $bounds.Size)

    $scale = 1.0
    if ($MaxWidth -gt 0 -and $bitmap.Width -gt $MaxWidth) {
        $scale = $MaxWidth / $bitmap.Width
    }
    $width = [int]($bitmap.Width * $scale)
    $height = [int]($bitmap.Height * $scale)

    if ($scale -lt 1.0) {
        $small = New-Object System.Drawing.Bitmap $width, $height
        $graphics2 = [System.Drawing.Graphics]::FromImage($small)
        try {
            $graphics2.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
            $graphics2.DrawImage($bitmap, 0, 0, $width, $height)
            $small.Save($temp, [System.Drawing.Imaging.ImageFormat]::Png)
        } finally {
            $graphics2.Dispose()
            $small.Dispose()
        }
    } else {
        $bitmap.Save($temp, [System.Drawing.Imaging.ImageFormat]::Png)
    }
    Move-Item -LiteralPath $temp -Destination $Path -Force
} finally {
    if (Test-Path -LiteralPath $temp) {
        Remove-Item -LiteralPath $temp -Force -ErrorAction SilentlyContinue
    }
    $graphics.Dispose()
    $bitmap.Dispose()
}

Write-Output $Path
