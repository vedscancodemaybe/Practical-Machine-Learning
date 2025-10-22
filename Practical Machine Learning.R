library(tidyverse)
library(tidymodels)
library(mlbench)
library(ranger)
library(xgboost)
library(vip)
set.seed(2025)

data(PimaIndiansDiabetes)
df <- as_tibble(PimaIndiansDiabetes)

zero_na_cols <- c("glucose","pressure","triceps","insulin","mass")
df <- df %>% mutate(across(all_of(zero_na_cols), ~ na_if(., 0)))

split <- initial_split(df, prop = 0.8, strata = diabetes)
train_tbl <- training(split)
test_tbl  <- testing(split)

folds <- vfold_cv(train_tbl, v = 5, strata = diabetes)

rec <- recipe(diabetes ~ ., data = train_tbl) %>%
    step_impute_median(all_numeric_predictors()) %>%
    step_normalize(all_numeric_predictors()) %>%
    step_dummy(all_nominal_predictors()) %>%
    step_zv(all_predictors())

log_spec <- logistic_reg(mode = "classification", penalty = tune(), mixture = 0) %>%
    set_engine("glmnet")

rf_spec <- rand_forest(trees = 1000, mtry = tune(), min_n = tune(), mode = "classification") %>%
    set_engine("ranger", importance = "impurity")

xgb_spec <- boost_tree(trees = tune(), tree_depth = tune(), learn_rate = tune(), loss_reduction = tune(), sample_size = tune(), mtry = tune(), mode = "classification") %>%
    set_engine("xgboost")

log_wf <- workflow() %>% add_model(log_spec) %>% add_recipe(rec)
rf_wf  <- workflow() %>% add_model(rf_spec)  %>% add_recipe(rec)
xgb_wf <- workflow() %>% add_model(xgb_spec) %>% add_recipe(rec)

log_grid <- grid_regular(penalty(), levels = 10)
rf_grid <- grid_random(mtry(range = c(1, ncol(train_tbl)-1)), min_n(range = c(2, 10)), size = 12)
xgb_grid <- grid_random(
    trees(range = c(100, 1000)),
    tree_depth(range = c(2, 8)),
    learn_rate(range = c(0.01, 0.3)),
    loss_reduction(range = c(0, 5)),
    sample_size(range = c(0.5, 1)),
    mtry(range = c(1, ncol(train_tbl)-1)),
    size = 20
)

metrics <- metric_set(roc_auc, accuracy, sensitivity, specificity, ppv)

set.seed(2025)
log_res <- tune_grid(log_wf, resamples = folds, grid = log_grid, metrics = metrics, control = control_grid(save_pred = TRUE))
set.seed(2025)
rf_res  <- tune_grid(rf_wf,  resamples = folds, grid = rf_grid,  metrics = metrics, control = control_grid(save_pred = TRUE))
set.seed(2025)
xgb_res <- tune_grid(xgb_wf, resamples = folds, grid = xgb_grid, metrics = metrics, control = control_grid(save_pred = TRUE))

best_log <- select_best(log_res, "roc_auc")
best_rf  <- select_best(rf_res,  "roc_auc")
best_xgb <- select_best(xgb_res, "roc_auc")

final_log_wf <- finalize_workflow(log_wf, best_log)
final_rf_wf  <- finalize_workflow(rf_wf,  best_rf)
final_xgb_wf <- finalize_workflow(xgb_wf, best_xgb)

set.seed(2025)
log_fit <- last_fit(final_log_wf, split = split, metrics = metrics)
set.seed(2025)
rf_fit  <- last_fit(final_rf_wf,  split = split, metrics = metrics)
set.seed(2025)
xgb_fit <- last_fit(final_xgb_wf, split = split, metrics = metrics)

collect_metrics(log_fit)
collect_metrics(rf_fit)
collect_metrics(xgb_fit)

log_final_fit <- pull_workflow_fit(log_fit$.workflow[[1]])
rf_final_fit  <- pull_workflow_fit(rf_fit$.workflow[[1]])
xgb_final_fit <- pull_workflow_fit(xgb_fit$.workflow[[1]])

test_predictions_log <- log_fit %>% collect_predictions()
test_predictions_rf  <- rf_fit  %>% collect_predictions()
test_predictions_xgb <- xgb_fit %>% collect_predictions()

conf_mat(test_tbl$diabetes, test_predictions_log$.pred_class) %>% autoplot(type = "heatmap")
conf_mat(test_tbl$diabetes, test_predictions_rf$.pred_class)  %>% autoplot(type = "heatmap")
conf_mat(test_tbl$diabetes, test_predictions_xgb$.pred_class) %>% autoplot(type = "heatmap")

roc_auc(test_predictions_log, truth = diabetes, .pred_pos)
roc_auc(test_predictions_rf,  truth = diabetes, .pred_pos)
roc_auc(test_predictions_xgb, truth = diabetes, .pred_pos)

vip(rf_final_fit$fit, num_features = 10)
vip(xgb_final_fit$fit, num_features = 10)

final_model <- final_xgb_wf %>% fit(data = bind_rows(training(split)))
saveRDS(final_model, file = "final_xgb_model.rds")
