options(repos = c(CRAN = "https://cloud.r-project.org"))

install.packages("BiocManager")
BiocManager::install("rhdf5")

needed <- c(
  "tidyverse",
  "glue",
  "skimr",
  "Matrix",
  "usdm",
  "mice",
  "caret",
  "miceRanger",
  "naniar",
  "ipred",
  "rpart",
  "MplusAutomation",
  "devtools"
)

inst <- rownames(installed.packages())
missing <- setdiff(needed, inst)
if (length(missing)) {
  message("Installing: ", paste(missing, collapse = ", "))
  install.packages(missing)
} else {
  message("All required packages already installed.")
}

# Set MPLUS_CMD if Mplus is found
suppressWarnings(suppressMessages(requireNamespace("MplusAutomation", quietly = TRUE)))
mp <- tryCatch(MplusAutomation::detectMplus(), error = function(e) NA_character_)
if (!is.na(mp) && nzchar(mp)) {
  Sys.setenv(MPLUS_CMD = mp)
  message("Mplus detected at: ", mp)
} else {
  message("Mplus not auto-detected. Set manually, e.g.:",
          "\n  Sys.setenv(MPLUS_CMD = '/path/to/Mplus.exe')")
}