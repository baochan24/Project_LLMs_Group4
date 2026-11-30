param([switch]$ExportPdf)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$documentPath = Join-Path $projectRoot 'docs\Bao_Cao_LLMs_Nhom_4_Outline_Moi.docx'
$previewPath = Join-Path $projectRoot 'docs\Bao_Cao_LLMs_Nhom_4_Outline_Moi.pdf'
$wordApp = $null
$reportDoc = $null
try {
    $wordApp = New-Object -ComObject Word.Application
    $wordApp.Visible = $false
    $wordApp.DisplayAlerts = 0
    $wordApp.AutomationSecurity = 3
    $reportDoc = $wordApp.Documents.Open($documentPath, $false, $false)
    $reportDoc.Repaginate()
    $null = $reportDoc.Fields.Update()
    $pageCount = $reportDoc.ComputeStatistics(2)
    $reportDoc.Save()
    Write-Output "WORD_RENDERED_PAGES=$pageCount"
    if ($ExportPdf) {
        $reportDoc.ExportAsFixedFormat($previewPath, 17)
        Write-Output "PDF_PREVIEW=$previewPath"
    }
}
finally {
    if ($null -ne $reportDoc) {
        $reportDoc.Close(0)
        $null = [System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($reportDoc)
    }
    if ($null -ne $wordApp) {
        $wordApp.Quit()
        $null = [System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($wordApp)
    }
}
