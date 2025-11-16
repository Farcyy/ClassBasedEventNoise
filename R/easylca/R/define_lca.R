#' Define LCA
#'
#' This command creates a settings environment for performing the easy LCA. It also performs basic checks to see if the information provided can be used to successfully perform an LCA.
#'
#' @param frame
#' This dataframe contains the data you want to perform the LCA on.
#' @param analysis_name
#' A name for the analysis. Please choose a meaningful short name that will also be used for constructing subfolders needed for the files. Date and time will be added to the name automatically.
#' @param id_variable Variable in data frame that contains the unique ids for samples. Will not be included in the analysis.
#' @param weight_variable Variable that contains weightings for all samples in the data set (optional).
#' @param nclasses The maximum number of classes the LCA should be performed for.
#' @param starts Number of random starts for each class and model type. It is advisable to use numbers of the form 2^X*10. Must be provided either as single integer or in the form of a List with six entries for the 6 model types, each entry comprising an integer vector of length nclasses.
#' @param cores The number of cores to use when performing the LCA.
#' @param use Character vector with all variables in the data frame used for the LCA. All other variables will be saved as auxiliary variables in the LCA and not used for computing.
#' @param categoricals Character vector with all ordinal (ordered) variables. Categorical variables must be stored as integers > 0.
#' @param nominal Character vector with all nominal (multinomial) variables; must be a subset of `categoricals`.
#' @param censored_above Character vector with all censored above variables.
#' @param censored_below Character vector with all censored below variables.
#' @param inflated Character vector with all zero-inflated variables (can only be censored or poisson/negbin). Inflation is always assumed to vary between classes.
#' @param poisson Character vector with all poisson-distributed variables. Poisson-distributed variables must be positive integers.
#' @param negbin Character vector with all negative-binomial-distributed variables. Negative-binomial-distributed variables must be positive integers.
#' @param lmrlrt Logical indicating whether to perform the Lo-Mendell-Rubin Likelihood Ratio Test. Attention: Takes a lot of time to perform.
#'
#' @return Environment with settings for the LCA that can be passed to the [perform_lca()] command.
#' @export
#' @examples
#' lca_settings <- define_lca(testdata,
#'  'test_lca',
#'  'id',
#'  nclasses = 2,
#'  starts = list(c(160, 320),
#'                c(160, 320),
#'                c(160, 320),
#'                c(320, 640),
#'                c(320, 640),
#'                c(320, 640)),
#'  use = c('var1', 'var2'),
#'  categoricals = 'var2',
#'  nominal = 'var2')

define_lca <- function(frame,
                       analysis_name,
                       id_variable,
                       weight_variable = character(),
                       nclasses = 4,
                       starts = 160,
                       cores = 16,
                       use = character(),
                       categoricals = character(),
                       nominal = character(),
                       censored_above = character(),
                       censored_below = character(),
                       inflated = character(),
                       poisson = character(),
                       negbin = character(),
                       lmrlrt = FALSE,
                       blrt = FALSE,
                       optseed = 42,
                       lrtstarts     = 120,
                       lrtbootstrap    = 300) {

  create_lca_environment <- function(lca) {
    lca$names <- colnames(lca$frame)
    if (length(lca$starts) == 1) {
      lca <- create_starts_list(lca)
    }
    lca <- write_time_to_analysis_name(lca)
    lca <- create_use_and_aux_variables(lca)
    lca <- create_free_variance(lca)
    lca <- create_correlate(lca)
    lca
  }

  create_use_and_aux_variables <- function(lca) {
    if (length(use) == 0) {
      lca$use <- colnames(frame)[!colnames(frame) %in% c(lca$id, lca$weights)]
      lca$auxvariables <- character()
    } else {
      lca$auxvariables <- setdiff(colnames(lca$frame), c(lca$use, lca$id, lca$weights))
    }
    lca
  }

  write_time_to_analysis_name <- function(lca) {
    currenttime <- format(Sys.time(), "%Y%m%d_%H-%M")
    lca$folder_name <- paste(lca$analysis_name, currenttime, sep = '_')
    lca
  }

  create_starts_list <- function(lca) {
    new_starts <- replicate(6, rep(lca$starts, lca$nclasses), simplify = FALSE)
    lca$starts <- new_starts
    lca
  }

  create_free_variance <- function(lca) {
    freevariance <- setdiff(lca$use, c(lca$nominal, lca$categoricals, lca$poisson, lca$negbin, lca$censored_above, lca$censored_below))
    lca$freevariance <- freevariance
    lca
  }

  create_correlate <- function(lca) {
    correlate <- setdiff(lca$use, c(lca$nominal, lca$categoricals, lca$poisson, lca$negbin, lca$censored_above, lca$censored_below))
    lca$correlate <- correlate
    lca
  }

  check_assertions <- function(lca) {
    if (!all(lca$use %in% lca$names)) stop('Some use variables not in data frame.')
    if (!(lca$id %in% lca$names)) stop('ID variable not in data frame.')
    if (lca$id %in% lca$use) stop('ID variable should not be in `use`.')
    if (lca$nclasses < 1) stop('`nclasses` must be >= 1.')
    if (lca$cores < 1) stop('`cores` must be >= 1.')
    if (length(lca$starts) != 6) stop('`starts` must be length 6 list or single integer.')
    if (any(sapply(lca$starts, length) != lca$nclasses)) stop('Each element of `starts` must length = nclasses.')
    # categoricals subset of use
    if (!all(lca$categoricals %in% lca$use)) stop('All `categoricals` must be in `use`.')
    # nominal subset of categoricals
    # categorical disjoint from continuous types
    disallowed <- intersect(lca$categoricals, c(lca$poisson, lca$negbin, lca$censored_above, lca$censored_below))
    if (length(disallowed) > 0) stop('Categoricals conflict with censored/poisson/negbin: ', paste(disallowed, collapse=', '))
    # inflated subset of count or censored
    if (!all(lca$inflated %in% c(lca$censored_above, lca$censored_below, lca$poisson, lca$negbin))) stop('`inflated` must be subset of censored/poisson/negbin.')
    # value checks
    if (!check_categorical_values(lca$frame, lca$categoricals)) stop('Categorical values must be integers >= 1 or NA.')
    if (any(sapply(lca$frame[lca$poisson], function(x) any(x < 0 | x != floor(x))))) stop('Poisson vars must be non-negative integers.')
    if (any(sapply(lca$frame[lca$negbin], function(x) any(x < 0 | x != floor(x))))) stop('Negbin vars must be non-negative integers.')
    if (any(nchar(colnames(lca$frame)) > 8)) stop('Variable names must be <= 8 characters for Mplus.')
  }

  check_categorical_values <- function(frame, cats) {
    all(vapply(frame[cats], function(col) all(is.na(col) | (col >= 1 & col == floor(col))), logical(1)))
  }

  lca <- list(
    frame           = frame,
    analysis_name   = analysis_name,
    id               = id_variable,
    weights         = weight_variable,
    use             = use,
    nclasses        = as.integer(nclasses),
    starts          = starts,
    cores           = as.integer(cores),
    categoricals    = categoricals,
    nominal         = nominal,
    censored_above  = censored_above,
    censored_below  = censored_below,
    inflated        = inflated,
    poisson         = poisson,
    negbin          = negbin,
    lmrlrt          = lmrlrt,
    blrt            = blrt,
    optseed         = optseed,
    lrtstarts       = lrtstarts,
    lrtbootstrap    = lrtbootstrap
  )

  lca <- create_lca_environment(lca)
  check_assertions(lca)

  structure(lca, class = 'lca_settings')
}
