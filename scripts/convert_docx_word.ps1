param(
    [Parameter(Mandatory=$true)][string]$Source,
    [Parameter(Mandatory=$true)][string]$Output
)
$ErrorActionPreference = 'Stop'
$wordInstance = $null
$documentInstance = $null
$ownedInstance = $false
try {
    $wordInstance = New-Object -ComObject Word.Application
    if ($wordInstance.Documents.Count -ne 0) {
        throw 'The converter did not obtain an empty isolated Word instance.'
    }
    $ownedInstance = $true
    $wordInstance.Visible = $false
    $wordInstance.DisplayAlerts = 0
    $sourcePath = (Get-Item -LiteralPath $Source).FullName
    $documentInstance = $wordInstance.Documents.Open($sourcePath, $false, $true, $false)
    $documentInstance.ExportAsFixedFormat([IO.Path]::GetFullPath($Output), 17)
} finally {
    if ($null -ne $documentInstance) {
        $closeOption = 0
        $documentInstance.Close([ref]$closeOption)
        [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($documentInstance)
    }
    if ($null -ne $wordInstance) {
        if ($ownedInstance) {
            $quitOption = 0
            $wordInstance.Quit([ref]$quitOption)
        }
        [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($wordInstance)
    }
}
