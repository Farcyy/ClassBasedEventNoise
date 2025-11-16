#!/usr/bin/env Rscript

# ===========================================================
# LCA_SRS_Config.R
# -----------------------------------------------------------
# Purpose
#   Configure and run Latent Class Analyses (LCA) for sound
#   reinforcement system configurations using Mplus via the local
#   'easylca' package. Performs nominal-variable imputation with
#   caret::train(method = "treebag").
#
# How to run (CLI)
#   From the repo root:
#     Rscript R/LCA_SRS_Config.R <nclasses> <starts> <models> <cores>
#
#   Arguments
#     nclasses : integer number of classes to enumerate (e.g., 3, 4, 5)
#     starts   : integer Mplus random starts (e.g., 500)
#     models   : integer number of model types to try (per easylca)
#     cores    : integer parallel cores to use
#
#   Example
#     Rscript R/LCA_SRS_Config.R 4 500 3 8
#
# Inputs
#   data/lca/lca_preprocessed_df.csv
#
# Outputs
#   data/lca/LCA_fullModel_YYYYMMDD_HH-MM/  (Mplus runs and summaries)
#
# Requirements
#   - Mplus installed and MPLUS_CMD set (see R/install_MPlusEnv.R)
#   - Local package directory 'R/easylca' available
# ===========================================================

# -----------------------------------------------------------
# Imports and bootstrap
# -----------------------------------------------------------
library(tidyverse)
library(stringr)
library(purrr)
library(glue)
library(tibble)
library(dplyr)
library(skimr)
library(Matrix)
library(usdm)
library(mice)
library(caret)
library(miceRanger)
library(naniar)

# Resolve repo-root from this script path
get_script_dir <- function() {
  cmd <- commandArgs(trailingOnly = FALSE)
  file_arg <- "--file="
  i <- grep(file_arg, cmd)
  if (length(i) > 0) return(dirname(normalizePath(sub(file_arg, "", cmd[i]))))
  if (!is.null(sys.frames()[[1]]$ofile)) return(dirname(normalizePath(sys.frames()[[1]]$ofile)))
  if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
    p <- rstudioapi::getActiveDocumentContext()$path
    if (nzchar(p)) return(dirname(normalizePath(p)))
  }
  getwd()
}
SCRIPT_DIR <- get_script_dir()
REPO_ROOT  <- normalizePath(file.path(SCRIPT_DIR, ".."), mustWork = FALSE)

# Important folders (always use data/lca for IO)
DATA_LCA <- file.path(REPO_ROOT, "data", "lca")
OUT_LCA  <- file.path(REPO_ROOT, "data", "lca")
dir.create(OUT_LCA, recursive = TRUE, showWarnings = FALSE)

# Ensure devtools exists, then load local 'easylca' from R/easylca
if (!requireNamespace("devtools", quietly = TRUE)) install.packages("devtools")
devtools::load_all(file.path(REPO_ROOT, "R", "easylca"))

# -----------------------------------------------------------
# Parse CLI arguments
# -----------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) {
  stop(
    "Usage: Rscript R/LCA_SRS_Config.R <nclasses> <starts> <models> <cores>",
    call. = FALSE
  )
}

# 1) Coerce CLI args
nclasses <- as.integer(args[1])
starts   <- as.integer(args[2])
models   <- as.integer(args[3])
cores    <- as.integer(args[4])

# -----------------------------------------------------------
# Load data and select variables
# -----------------------------------------------------------
# Read preprocessed LCA dataframe
d1 <- read_csv(file.path(DATA_LCA, "lca_preprocessed_df.csv"), show_col_types = FALSE)

# Define variable blocks (ASCII only)
ord_cols <- c("HI_MAIN", "LR_MAIN", "N_SUB")
nom_cols <- c("REF_MAIN", "REF_SUB", "ROT_MAIN", "CONF_SCD", "CONF_SUB")
aux_cols <- c(
  # Secondary references / rotations (one-hot)
  "REFStwD", "REFSghE", "REFSNoSp", "REFSsvP",
  "ROTSNOSC", "ROTSfvH", "ROTSzrH", "ROTSfvHA", "ROTSzrHA",
  # Roles
  "Rolearti", "Rolebook", "Roleorga", "Roleothe", "Roleprod", "Rolesoun",
  # Workshops
  "Workacou", "Workcomm", "Workeven", "Worklega", "Workothe", "Worksoun",
  # Districts
  "Beziauss", "Bezichaw", "Bezifrik", "Bezilich", "Bezimarh", "Bezimitt", "Bezineuk",
  "Bezipank", "Bezirein", "Bezistez", "Bezitems", "Bezitrek",
  # Locations
  "Locaaban", "Locaothe", "Locapark", "Locapriv", "Locastre", "Locawate",
  # Season
  "SeasFall", "SeasSpri", "SeasSumm", "SeasWint",
  # Music genres
  "MusiAmbi", "MusiDown", "MusiRegg", "MusiSons", "Musidrum", "Musifolk", "Musifunk",
  "Musihard", "Musihiph", "Musihous", "Musijazz", "Musilati", "Musipop", "Musirock",
  "Musitech", "Musitran",
  # Stage / other sound sources
  "Stagdj", "Staggrou", "Stagrig", "Stagstag",
  "Otheamps", "Otheboom", "Othemoni", "Othenone", "Othepowe",
  # Gender / education
  "Genddive", "Gendfema", "Gendmale",
  "EducComp", "EducGrad", "EducNovo", "EducSeco", "EducStil",
  # Ordinal / counts / flags used as auxiliaries
  "XRA_SIZE", "NOIS_APL", "SWACenLr", "SC_DifV", "SC_DifH", "N_MAIN",
  "Frequenc", "Professi", "NumberCo",
  # Likert blocks: commerciality and practices
  "PARTIC", "NOPROF", "FAMATM", "NOWADV", "INTCOM", "NOFEE", "PRIVAT", "SELFOR",
  "Phase", "Limiter", "Reducing", "Orientat", "FOHMeasu", "DistrMea", "Continge",
  "Communic", "Prognosi"
)
id_col    <- "ID"
keep_cols <- c(ord_cols, nom_cols, aux_cols, id_col)

# Reduce to working set and quick structure check
d1 <- d1 %>% select(all_of(keep_cols))
skim(d1)

# -----------------------------------------------------------
# Impute ONLY the nominal indicators via treebag
# -----------------------------------------------------------
all_preds <- c(ord_cols, nom_cols)

for (v in nom_cols) {
  # Identify missing rows for this nominal variable
  na_idx <- which(is.na(d1[[v]]))
  if (length(na_idx) == 0) next

  # Predictors: use all ordinals + all other nominals
  pred_vars <- setdiff(all_preds, v)

  # Split train vs. predict frames
  train_df <- d1 %>% slice(-na_idx) %>% select(all_of(pred_vars))
  new_df   <- d1 %>% slice( na_idx) %>% select(all_of(pred_vars))

  # Outcome vector and factorize predictors
  train_y   <- factor(d1[[v]][-na_idx])
  train_x_f <- train_df %>% mutate(across(everything(), as.factor))
  new_x_f   <- new_df   %>% mutate(across(everything(), as.factor))

  # Fit treebag and predict
  bag_fit <- train(
    x = train_x_f,
    y = train_y,
    method = "treebag",
    nbagg = 1000,
    trControl = trainControl(method = "none")
  )
  d1[[v]][na_idx] <- as.integer(as.character(predict(bag_fit, new_x_f)))
}

# Post-imputation check
skim(d1)

# -----------------------------------------------------------
# LCA enumeration 
# -----------------------------------------------------------
use_vars <- c(ord_cols, nom_cols)
aux_vars <- setdiff(names(d1), c("ID", use_vars))
cat_vars <- ord_cols
nom_vars <- nom_cols

missing_use <- setdiff(use_vars, names(d1))
if (length(missing_use)) stop("Missing use variables: ", paste(missing_use, collapse = ", "))

message("Mode: fullModel (BLRT disabled)")
message("Use vars: ", paste(use_vars, collapse = ", "))
message(
  "Aux vars (", length(aux_vars), "): ", paste(head(aux_vars, 10), collapse = ", "),
  if (length(aux_vars) > 10) " ..." else ""
)

# Force outputs into data/lca by temporarily switching wd
owd <- getwd()
setwd(OUT_LCA)
on.exit(setwd(owd), add = TRUE)

# Define settings with a plain analysis_name (easylca appends timestamp)
settings <- define_lca(
  frame         = d1,
  analysis_name = "LCA_fullModel",
  id_variable   = "ID",
  nclasses      = nclasses,
  starts        = starts,
  cores         = cores,
  use           = use_vars,
  categoricals  = cat_vars,
  nominal       = nom_vars,
  lmrlrt        = TRUE,
  blrt          = FALSE
)

# Fit and optionally recurse (rerun best)
fit <- perform_lca(settings = settings, modeltypes = models)
fit <- rerun_lca(easylca = fit, recursive = TRUE)

message("Results written under: ", OUT_LCA)

# -----------------------------------------------------------
# Result object
# -----------------------------------------------------------
results <- list(mode = "fullModel", out_root = OUT_LCA, fit = fit)