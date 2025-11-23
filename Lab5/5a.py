
system("apt-get update && apt-get install -y libgsl-dev")


install_if_missing <- function(p) {
  if (!require(p, character.only = TRUE)) {
    install.packages(p, repos = "https://cran.rstudio.com/")
    library(p, character.only = TRUE)
  }
}


install_if_missing("bnlearn")
install_if_missing("e1071")
install_if_missing("caret")
install_if_missing("BiocManager")


if (!require("gRain", character.only = TRUE)) {
  BiocManager::install("gRain", update = FALSE, ask = FALSE)
  library(gRain)
}


course.grades <- read.table("/content/2020_bn_nb_data.txt", header = TRUE)


course.grades[] <- lapply(course.grades, function(x) {
    if (is.character(x)) as.factor(x) else x
})

if (!"QP" %in% colnames(course.grades)) {
    stop("The 'QP' variable does not exist in the dataset.")
}

cat("Learning Network Structure...\n")
course.grades.net <- hc(course.grades)

options(repr.plot.width=10, repr.plot.height=8)
plot(course.grades.net, main = "Learned Bayesian Network Structure")

course.grades.net.fit <- bn.fit(course.grades.net, course.grades)

print(nodes(course.grades.net))

input_grades <- data.frame(
    EC100 = factor("DD", levels = levels(course.grades$EC100)),
    IT101 = factor("CC", levels = levels(course.grades$IT101)),
    MA101 = factor("CD", levels = levels(course.grades$MA101))
)

tryCatch({
    predicted_ph100 <- predict(course.grades.net.fit, node = "PH100",
                             data = input_grades, method = "exact")
    cat("\nPrediction Result:\n")
    cat("Predicted grade in PH100 given (EC100=DD, IT101=CC, MA101=CD) is:", as.character(predicted_ph100), "\n")
}, error = function(e) {
    cat("\nExact inference failed (likely gRain issue). Using Likelihood Weighting instead.\n")
    predicted_ph100 <- predict(course.grades.net.fit, node = "PH100",
                             data = input_grades, method = "bayes-lw")
    cat("Predicted grade:", as.character(predicted_ph100), "\n")
})

cat("\nStarting Comparison Loop (20 Trials)...\n")
set.seed(123)
n_trials <- 20
accuracy_results_nb <- numeric(n_trials)
accuracy_results_bn <- numeric(n_trials)

for (i in 1:n_trials) {
    train_index <- sample(1:nrow(course.grades), size = 0.7 * nrow(course.grades))
    train_data <- course.grades[train_index, ]
    test_data <- course.grades[-train_index, ]

    nb_classifier <- naiveBayes(QP ~ ., data = train_data)
    predictions_nb <- predict(nb_classifier, newdata = test_data)
    cm_nb <- confusionMatrix(predictions_nb, test_data$QP)
    accuracy_results_nb[i] <- cm_nb$overall['Accuracy']

    bayes_net <- hc(train_data)
    bayes_net_fit <- bn.fit(bayes_net, train_data)

    bayes_predictions <- predict(bayes_net_fit, node = "QP", data = test_data, method = "parents")
    cm_bayes <- confusionMatrix(bayes_predictions, test_data$QP)
    accuracy_results_bn[i] <- cm_bayes$overall['Accuracy']
}

cat("\n------------------------------------------------\n")
cat("FINAL RESULTS (Mean Accuracy over 20 trials)\n")
cat("------------------------------------------------\n")
cat("Naive Bayes Mean Accuracy:      ", mean(accuracy_results_nb, na.rm = TRUE), "\n")
cat("Bayesian Network Mean Accuracy: ", mean(accuracy_results_bn, na.rm = TRUE), "\n")