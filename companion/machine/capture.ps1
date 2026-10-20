# Снимок экрана. Вызывается из companion/machine/screen.py.
#
# Снимок нужен, чтобы она могла посмотреть на экран своими глазами, а не
# гадать по заголовку окна. Скрипт ничего не меняет: только читает кадр и
# сохраняет его в файл. Разрешение уменьшается, чтобы картинка не съедала
# лимит запроса к модели.

param(
    [Parameter(Mandatory = $true)][string]$Path,
    [int]$MaxWidth = 1280,
    [switch]$Primary
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

if ($Primary) {
    $bounds = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
} else {
    $bounds = [System.Windows.Forms.SystemInformation]::VirtualScreen
}

if ($bounds.Width -le 0 -or $bounds.Height -le 0) {
    throw 'Экран недоступен'
}

$bitmap = New-Object System.Drawing.Bitmap $bounds.Width, $bounds.Height
$graphics = [System.Drawing.Graphics]::FromImage($bitmap)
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
            $small.Save($Path, [System.Drawing.Imaging.ImageFormat]::Png)
        } finally {
            $graphics2.Dispose()
            $small.Dispose()
        }
    } else {
        $bitmap.Save($Path, [System.Drawing.Imaging.ImageFormat]::Png)
    }
} finally {
    $graphics.Dispose()
    $bitmap.Dispose()
}

Write-Output $Path
