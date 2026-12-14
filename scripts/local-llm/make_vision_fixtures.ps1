<#
.SYNOPSIS
Creates deterministic image fixtures for the local vision probe.

The fixtures are generated instead of being downloaded so that the expected
answer is known exactly: a red circle, a blue rectangle, a green triangle and
a text line with a number.

.EXAMPLE
powershell -File make_vision_fixtures.ps1 -OutDir <directory>
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$OutDir
)

Add-Type -AssemblyName System.Drawing

if (-not (Test-Path $OutDir)) {
    New-Item -ItemType Directory -Path $OutDir | Out-Null
}

function New-Canvas {
    param([int]$Width, [int]$Height)
    $bitmap = New-Object System.Drawing.Bitmap $Width, $Height
    $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
    $graphics.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $graphics.Clear([System.Drawing.Color]::White)
    return @($bitmap, $graphics)
}

# Fixture 1: shapes and a number.
$bitmap, $graphics = New-Canvas -Width 640 -Height 360
$red = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(220, 40, 40))
$blue = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(40, 80, 220))
$green = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(40, 170, 70))
$graphics.FillEllipse($red, 40, 60, 160, 160)
$graphics.FillRectangle($blue, 240, 60, 180, 160)
$graphics.FillPolygon($green, [System.Drawing.Point[]]@(
    (New-Object System.Drawing.Point 480, 220),
    (New-Object System.Drawing.Point 540, 60),
    (New-Object System.Drawing.Point 600, 220)
))
$font = New-Object System.Drawing.Font "Arial", 28
$brush = [System.Drawing.Brushes]::Black
$graphics.DrawString("TEST 42", $font, $brush, 40, 260)
$graphics.DrawString("KEY", $font, $brush, 240, 260)
$graphics.DrawString("OK", $font, $brush, 500, 250)
$first = Join-Path $OutDir "vision-shapes.png"
$bitmap.Save($first, [System.Drawing.Imaging.ImageFormat]::Png)
$graphics.Dispose()
$bitmap.Dispose()

# Fixture 2: a bar chart with three columns.
$bitmap, $graphics = New-Canvas -Width 640 -Height 360
$axis = New-Object System.Drawing.Pen ([System.Drawing.Color]::Black), 3
$graphics.DrawLine($axis, 60, 300, 600, 300)
$graphics.DrawLine($axis, 60, 300, 60, 40)
$heights = @(120, 200, 80)
$colors = @(
    [System.Drawing.Color]::FromArgb(220, 60, 60),
    [System.Drawing.Color]::FromArgb(60, 160, 220),
    [System.Drawing.Color]::FromArgb(90, 190, 90)
)
$labels = @("A", "B", "C")
for ($index = 0; $index -lt 3; $index++) {
    $x = 100 + $index * 160
    $brush = New-Object System.Drawing.SolidBrush $colors[$index]
    $graphics.FillRectangle($brush, $x, 300 - $heights[$index], 110, $heights[$index])
    $graphics.DrawString($labels[$index], $font, $brush, $x + 45, 310)
}
$graphics.DrawString("CHART", $font, $brush, 60, 10)
$second = Join-Path $OutDir "vision-chart.png"
$bitmap.Save($second, [System.Drawing.Imaging.ImageFormat]::Png)
$graphics.Dispose()
$bitmap.Dispose()

Write-Output $first
Write-Output $second
