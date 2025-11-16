#' CREATE MPLUS TEMPLATES ACCORDING TO THE SPECIFICATIONS MADE
#'
#' @param lcasettings Settings for the lca, including data, variable specification, and additional technical specifications. Please use the define_lca() command to generate the settings and refer to its documentation for further details.
#' @return List of character vectors with model templates. Also saves them as .txt files in a subfolder with timestamp in the current working directory.

create_templates <- function(settings){
  make_templates_from_parts <- function(settings){
    templates <- vector("list", length = 6)
    for (i in seq(6)) {
      templates[[i]] <- c(headers[[i]],
                          '',
                          variable_specs[[i]],
                          '',
                          models[[i]],
                          '',
                          analysis[[i]],
                          '',
                          plot_save[[i]])
    }
    templates
  }

  headers <- create_headers(settings)
  variable_specs <- create_variable_specs(settings)
  models <- create_models(settings)
  analysis <- create_analysis(settings)
  plot_save <- create_plot_save(settings)

  templates <- make_templates_from_parts()
  save_templates(templates, settings)
  return(templates)
}

create_headers <- function(settings){
  headers <- list()
  for(i in seq(6)){
    extended_name <- paste0(settings$analysis_name, '_model', i, '_lca')
    model_header <- c('[[init]]',
                      'iterators = classes;',
                      paste0('classes = 1:', settings$nclasses, ';'),
                      paste0('classname#classes = ',
                             paste(sprintf("%02d", 1:settings$nclasses), collapse = ' '), ';'),
                      paste0('filename = \"[[classname#classes]]_', extended_name,'.inp\";'),
                      paste0('outputDirectory = \"', extended_name, '\";'),
                      paste0('[[/init]]'),
                      '',
                      paste0('TITLE: ', settings$analysis_name, '[[classes]] classes'),
                      paste0('DATA: FILE IS ', extended_name, '.dat;'))
    headers <- c(headers, list(model_header))
  }
  headers
}

create_variable_specs <- function(settings){
  variable_specs <- c('VARIABLE:',
                      paste0('NAMES = ', paste(settings$names, collapse = ' '), ';'),
                      paste0('IDVARIABLE = ', settings$id, ';'),
                      paste0('USEVARIABLES = ', paste(settings$use, collapse = ' '), ';'))

  if(length(settings$categoricals) != 0){
    variable_specs <- c(variable_specs,
                        paste0('CATEGORICAL = ', paste(settings$categorical, collapse = ' '), ';'))
  }

  if(length(settings$nominal) != 0){
    variable_specs <- c(variable_specs,
                        paste0('NOMINAL = ', paste(settings$nominal, collapse = ' '), ';'))
  }

  if (length(settings$censored_above) != 0 || length(settings$censored_below) != 0){
    censoring <- create_censoring(settings)
    variable_specs <- c(variable_specs, censoring)
  }

  if (length(settings$poisson) != 0 || length(settings$negbin) != 0){
    censoring <- create_count(settings)
    variable_specs <- c(variable_specs, censoring)
  }


  ## === CHANGED: put (method) after EACH auxiliary variable ===
  if(length(settings$auxvariables) != 0){
    aux_method <- if (!is.null(settings$aux_method)) settings$aux_method else 'bch'

    # If aux_method is a single string, repeat it for all variables
    if (length(aux_method) == 1) {
      aux_method <- rep(aux_method, length(settings$auxvariables))
    } else if (length(aux_method) != length(settings$auxvariables)) {
      stop("aux_method must be length 1 or the same length as auxvariables.")
    }

    aux_with_methods <- paste(paste0(settings$auxvariables, " (", aux_method, ")"),
                              collapse = " ")
    variable_specs <- c(variable_specs, paste0("AUXILIARY = ", aux_with_methods, ";"))
  }
  ## ===========================================================

  
  if(length(settings$weights) == 1){
    variable_specs <- c(variable_specs,
                        paste0('WEIGHT IS ', settings$weights, ';'))
  }
  
  variable_specs <- c(variable_specs,
                      'MISSING = .;',
                      'CLASSES = class ([[classes]]);')
  variable_specs <- rep(list(variable_specs), times = 6)
  variable_specs
}

create_censoring <- function(settings) {
  censoring <- 'CENSORED ='
  censoring <- add_type_inflation_specification_to_variable_listing(censoring, settings$censored_above, 'a', settings$inflated)
  censoring <- add_type_inflation_specification_to_variable_listing(censoring, settings$censored_below, 'b', settings$inflated)
  censoring <- paste0(censoring, ';')
}

create_count <- function(settings) {
  count <- 'COUNT ='
  count <- add_type_inflation_specification_to_variable_listing(count, settings$poisson, 'p', settings$inflated)
  count <- add_type_inflation_specification_to_variable_listing(count, settings$negbin, 'nb', settings$inflated)
  count <- paste0(count, ';')
}

add_type_inflation_specification_to_variable_listing <- function(listing, variables, type, inflated){
  for (var in variables){
    if (var %in% inflated){
      listing <- paste0(listing, ' ', var, ' (', type, 'i)')
    }
    else {listing <- paste0(listing, ' ', var, ' (', type, ')')}
  }
  listing
}

create_analysis <- function(settings){
  analysis <- list()
  for (model in seq(6)){
    model_analysis <- c('ANALYSIS:',
                        'TYPE = MIXTURE;',
                        paste0('PROCESSORS = ', settings$cores, ';'))

    # helper: coerce lrtstarts to 4 ints: k-1_init, k-1_final, k_init, k_final
    coerce_lrtstarts <- function(x){
      if (length(x) == 4L) return(as.integer(x))
      if (length(x) == 1L) return(as.integer(c(0, 0, x, max(1L, round(x/4)))))
      stop('`lrtstarts` must be length 1 or 4.')
    }

    for (class in seq(settings$nclasses)){
      if (isTRUE(settings$blrt)) {
        ls4 <- coerce_lrtstarts(settings$lrtstarts)
        class_block <- c(
          paste0('[[classes = ', class ,']]'),
          'STARTS = 0;',
          paste0('OPTSEED = ', settings$optseed, ';'),
          paste0('LRTSTARTS = ', paste(ls4, collapse = ' '), ';'),
          paste0('LRTBOOTSTRAP = ', settings$lrtbootstrap, ';'),
          paste0('[[/classes = ', class, ']]')
        )
      } else {
        modelclass_starts <- settings$starts[[model]][class]
        class_block <- c(
          paste0('[[classes = ', class ,']]'),
          paste0('STITERATIONS = ', as.integer(modelclass_starts/5), ';'),
          paste0('STARTS = ', modelclass_starts, ' ', as.integer(modelclass_starts/5), ';'),
          paste0('[[/classes = ', class, ']]')
        )
      }
      model_analysis <- c(model_analysis, class_block)
    }
    analysis <- c(analysis, list(model_analysis))
  }
  analysis
}

create_plot_save <- function(settings){
  plot_save <- list()
  for(i in seq(6)){
    extended_name <- paste0(settings$analysis_name, '_model', i, '_lca')

    outs <- c('SVALUES', 'ENTROPY', 'TECH1', 'TECH4')
    if (isTRUE(settings$lmrlrt)) outs <- c(outs, 'TECH11')
    if (isTRUE(settings$blrt))   outs <- c(outs, 'TECH14')

    model_plot_save <- c('OUTPUT:',
                         paste(paste(outs, collapse = ' '), ';'),
                         'PLOT: TYPE=PLOT1 PLOT2 PLOT3;',
                         'SAVEDATA:',
                         paste0('FILE IS ', extended_name, '_[[classes]].dat'),
                         'SAVE = CPROBABILITIES BCHWEIGHTS;')
    plot_save <- c(plot_save, list(model_plot_save))
  }
  plot_save
}

save_templates <- function(templates, settings){
  if(! dir.exists(settings$folder_name)){
    dir.create(settings$folder_name)
  }
  for(i in seq(6)){
    writeLines(templates[[i]],
               paste0(settings$folder_name, '/', settings$analysis_name, '_model', i, '_template.txt'))
  }
}
