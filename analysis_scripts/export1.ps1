param([string]$n, [int]$refresh = 1)
$base = Join-Path ([Environment]::GetFolderPath('Desktop')) ([string]::new([char[]](0x5E4,0x5E8,0x5D5,0x5D9,0x5E7,0x5D8,0x20,0x5D2,0x5DE,0x5E8)))
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$word.Options.Pagination = $true
$d = $word.Documents.Open((Join-Path $base "$n.docx"), $false, $false, $false)
(Get-Date).ToString("HH:mm:ss") + " opened"
if ($refresh) {
  foreach ($t in $d.TablesOfContents) { $t.Update() }
  foreach ($t in $d.TablesOfFigures) { $t.Update() }
  $d.Fields.Update() | Out-Null
  foreach ($t in $d.TablesOfContents) { $t.Update() }
  foreach ($t in $d.TablesOfFigures) { $t.Update() }
  $d.Save()
  (Get-Date).ToString("HH:mm:ss") + " fields updated and saved"
}
$d.SaveAs2((Join-Path $base "$n.pdf"), 17)
(Get-Date).ToString("HH:mm:ss") + " $n pdf, pages: " + $d.ComputeStatistics(2)
$d.Close(0)
$word.Quit()
