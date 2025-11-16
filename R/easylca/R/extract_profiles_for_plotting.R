extract_profile_for_plotting <- function(model, settings){
  profiles <- extract_profile(model, settings)
  means <- get_means_from_profiles(profiles)
  errors <- get_errors_from_profiles(profiles, means)

  means <- correct_negbin_poisson_means(means, settings)
  errors <- correct_negbin_poisson_errors(means, errors, profiles, settings)
  pzero <- get_pzero_from_profiles(profiles)
  categorical <- get_categorical_from_profiles(profiles)

  metric <- combine_metric_items(means, errors, pzero)
  metric <- calculate_ypos_for_pzero(metric)
  profile_ready <- rbind(metric, categorical)
  profile_ready
}


extract_profile<- function(model, settings){
  .make_empty_frame <- function(){
    data.frame(param = character(),
           item = character(),
           est = numeric(),
           se = numeric(),
           est_se = numeric(),
           pval = numeric(),
           segment = character(),
           level = numeric())
  }

  if(!is.null(model[["parameters"]][["probability.scale"]])){
    profile_categorical<-model[["parameters"]][["probability.scale"]] %>% as.data.frame() %>%
      dplyr::rename(item=param,level=category,segment=LatentClass) %>%
      dplyr::mutate(param = 'Probabilities') %>%
      dplyr::mutate(level=as.integer(level)-1)
  }
  else {profile_categorical  <- .make_empty_frame()}

  if(!is.null(model[["parameters"]][["unstandardized"]])){
    profile_metric <- model[["parameters"]][["unstandardized"]] %>% as.data.frame() %>%
      dplyr::rename(item=param,param=paramHeader, segment=LatentClass) %>%
      dplyr::mutate(level = NA) %>%
      dplyr::filter(param != 'Thresholds') %>%
      dplyr::filter(!stringr::str_detect(item, 'CLASS#[0-9]+'))
  }
  else {profile_metric <- .make_empty_frame()}


  profile <- rbind(profile_metric, profile_categorical) %>%
    dplyr::mutate(est_se = as.double(ifelse(stringr::str_detect(est_se, '\\*'), NA, est_se))) %>%
    dplyr::mutate(item=tolower(item)) %>%
    dplyr::mutate_at(c("segment","level","item"),as.factor)

  relative_prevalences <- round((model[["class_counts"]][["modelEstimated"]][["proportion"]]*100),2)
  levels(profile$segment) <- paste0("class ",levels(profile$segment)," (",relative_prevalences,"%)")

  profile$count <- profile$segment
  levels(profile$count) <- round(model[['class_counts']][['modelEstimated']][['count']])
  profile$count <- as.numeric(levels(profile$count))[as.integer(profile$count)]

  profile %>% dplyr::mutate(est = ifelse(pval > 0.05, 0, est))
}


get_means_from_profiles <- function(profiles){
  profiles %>%
    dplyr::filter(! stringr::str_detect(item, '#1')) %>%
    dplyr::filter(stringr::str_detect(param, 'Means'))
}

get_errors_from_profiles <- function(profiles, means){ #CHANGED!
  # pull in the rows we care about
  raw <- profiles %>%
    filter(param %in% c("Variances", "Dispersion")) %>%
    left_join(means %>% select(item, segment, mean = est), by = c("item","segment"))
  
  # coerce and test
  raw_check <- raw %>%
    mutate(
      est_num  = suppressWarnings(as.numeric(est)),
      sd_num   = sqrt(est_num),
      mean_num = suppressWarnings(as.numeric(mean))
    )
  
  # find any rows where coercion failed
  bad <- raw_check %>%
    filter(
      (is.na(est_num)  & !is.na(est))  |
      (is.na(sd_num)   & !is.na(est_num)) |
      (is.na(mean_num) & !is.na(mean))
    ) %>%
    select(item, segment, est, est_num, sd_num, mean, mean_num)
  
  if(nrow(bad) > 0){
    message("Found non-numeric inputs in get_errors_from_profiles():")
    print(bad)
  }
  
  # now proceed with the numeric columns
  raw_check %>%
    transmute(
      upper   = mean_num + sd_num,
      lower   = mean_num - sd_num,
      segment, item
    )
}

correct_negbin_poisson_means <- function(means, settings){
  means %>%
    dplyr::mutate(est = ifelse(item %in% settings$negbin, exp(est), est)) %>%
    dplyr::mutate(est = ifelse(item %in% settings$poisson & est < 0, 0, est))
}

correct_negbin_poisson_errors <- function(means, errors, profiles, settings){ #CHANGED!
  # 0. Make sure the 'means' est column is numeric
  means_clean <- means %>%
    dplyr::mutate(est = as.numeric(as.character(est)))
  
  # 1. Negative-binomial errors (using Dispersion)
  errors_dispersion <- profiles %>%
    dplyr::filter(param == "Dispersion") %>%
    dplyr::select(item, segment, disp = est) %>%
    # coerce raw disp to numeric
    dplyr::mutate(disp = as.numeric(as.character(disp))) %>%
    # join in the mean (est) and the original errors (if any)
    dplyr::inner_join(
      means_clean, by = c("item", "segment")
    ) %>%
    dplyr::inner_join(
      errors,      by = c("item", "segment")
    ) %>%
    # now compute your upper/lower with disp & est both numeric
    dplyr::mutate(
      upper = est + sqrt(est + exp(disp) * est^2),
      lower = est - sqrt(est + exp(disp) * est^2)
    ) %>%
    dplyr::select(upper, lower, segment, item)
  
  # 2. Keep the original 'errors' rows for any non-negative-binomial items
  errors_dispersion_correct <- errors %>%
    dplyr::filter(!item %in% settings$negbin) %>%
    dplyr::bind_rows(errors_dispersion)
  
  # 3. Poisson items (variance=mean)
  errors_poisson <- means_clean %>%
    dplyr::filter(item %in% settings$poisson) %>%
    dplyr::mutate(
      # force negative means to zero
      est   = pmax(est, 0),
      upper = est + sqrt(est),
      lower = est - sqrt(est)
    ) %>%
    dplyr::select(upper, lower, segment, item)
  
  # 4. Combine: for non-Poisson take the dispersion-corrected set, then add Poisson
  result <- errors_dispersion_correct %>%
    dplyr::filter(!item %in% settings$poisson) %>%
    dplyr::bind_rows(errors_poisson)
  
  return(result)
}

get_pzero_from_profiles <- function(profiles){ #CHANGED!
  # 1. Grab only the #1 rows and coerce est → numeric
  df <- profiles %>%
    dplyr::filter(stringr::str_detect(item, "#1")) %>%
    dplyr::mutate(
      raw_est = est,
      est     = suppressWarnings( as.numeric(as.character(est)) )
    )
  
  # 2. Find any truly “bad” est values
  bad <- df %>%
    dplyr::filter(is.na(est) & !is.na(raw_est)) %>%
    dplyr::select(segment, item, raw_est)
  if(nrow(bad) > 0){
    message("Non-numeric `est` in get_pzero_from_profiles():")
    print(bad)
  }
  
  # 3. Compute pzero
  df %>%
    dplyr::mutate(
      # now that est is numeric, exp() will work
      pzero = exp(est) / (exp(est) + 1),
      pzero = round(pzero, 2),
      pzero = paste0("P(y ≤ 0)\n= ", pzero),
      item  = stringr::str_remove_all(item, "#1")
    ) %>%
    # 4. Drop the old columns we no longer need
    dplyr::select(-c(raw_est, est, se, est_se, pval, level))
}



get_categorical_from_profiles <- function(profiles) {
  profiles %>%
    dplyr::filter(param == 'Probabilities') %>%
    dplyr::mutate(upper = NA,
                  lower = NA,
                  pzero = '',
                  yposinflation = NA)
}

combine_metric_items <- function(means, errors, pzero){
  combined <- suppressMessages(dplyr::left_join(means, errors) %>%
                                 dplyr::left_join(pzero) %>%
                                 dplyr::mutate(pzero = ifelse(is.na(pzero), '', pzero)))
  combined
}

calculate_ypos_for_pzero <- function(allparameters){
  upperclass <- suppressMessages(allparameters %>%
                                   dplyr::group_by(.data[['item']]) %>% dplyr::slice_max(.data[['upper']], n = 1) %>% dplyr::ungroup() %>%
                                   dplyr::select('item', 'uppermax' = 'upper') %>%
                                   dplyr::right_join(allparameters))

  lowerclass <- suppressMessages(allparameters %>%
                                   dplyr::group_by(.data[['item']]) %>% dplyr::slice_min(.data[['lower']], n=1) %>% dplyr::ungroup() %>%
                                   dplyr::select('item', 'lowermin' = 'lower') %>% dplyr::right_join(upperclass))

  lowerclass %>%
    dplyr::mutate(paramrange = uppermax - lowermin,
                  yposinflation = lowermin - 0.3 * paramrange) %>%
    dplyr::select(-lowermin, -uppermax, -paramrange)
}
