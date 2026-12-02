# ============================================================
# FAKE REVIEW DETECTION AND TRUST SCORE ANALYSIS
# Using NLP and Machine Learning
# ============================================================

# ============================================================
# 1. INSTALL / LOAD REQUIRED PACKAGES
# ============================================================

required_packages <- c(
  "tidyverse",
  "tidytext",
  "stringr",
  "syuzhet",
  "randomForest",
  "pROC",
  "corrplot"
)

for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg)
  }
}

library(tidyverse)
library(tidytext)
library(stringr)
library(syuzhet)
library(randomForest)
library(pROC)
library(corrplot)


# ============================================================
# 2. LOAD / PREPARE DATASET
# ============================================================

# If reviews_300 already exists, use the SAME dataset.
# This prevents changing the dataset used for previous results.

if (exists("reviews_300")) {
  
  reviews <- reviews_300
  
} else if (file.exists("data/reviews.csv")) {
  
  reviews <- read.csv(
    "data/reviews.csv",
    stringsAsFactors = FALSE
  )
  
} else {
  
  stop(
    "Dataset not found.\n",
    "Please create/load your 300-review dataset as 'reviews_300'\n",
    "or place it at data/reviews.csv"
  )
}


# ============================================================
# 3. BASIC DATA CHECK
# ============================================================

cat("\n================ DATASET INFORMATION ================\n")

print(head(reviews))

cat("\nNumber of rows:", nrow(reviews), "\n")
cat("Number of columns:", ncol(reviews), "\n")

cat("\nColumn names:\n")
print(names(reviews))

cat("\nDataset structure:\n")
str(reviews)


# ============================================================
# 4. CHECK REQUIRED COLUMNS
# ============================================================

required_columns <- c("review", "label")

missing_columns <- setdiff(
  required_columns,
  names(reviews)
)

if (length(missing_columns) > 0) {
  stop(
    paste(
      "Missing required columns:",
      paste(missing_columns, collapse = ", ")
    )
  )
}


# ============================================================
# 5. ADD OPTIONAL COLUMNS IF THEY DO NOT EXIST
# ============================================================

if (!"review_id" %in% names(reviews)) {
  reviews$review_id <- seq_len(nrow(reviews))
}

if (!"location" %in% names(reviews)) {
  reviews$location <- "Hotel"
}

if (!"rating" %in% names(reviews)) {
  reviews$rating <- NA
}


# ============================================================
# 6. CLEAN REVIEW AND LABEL
# ============================================================

reviews$review <- as.character(reviews$review)

reviews$review <- str_squish(reviews$review)

# VERY IMPORTANT:
# label must be a FACTOR for Random Forest classification.

reviews$label <- trimws(
  tolower(
    as.character(reviews$label)
  )
)

# Convert label to factor
reviews$label <- factor(
  reviews$label,
  levels = c("genuine", "fake")
)


# ============================================================
# 7. VERIFY LABEL
# ============================================================

cat("\n================ LABEL CHECK ================\n")

cat("Label class:\n")
print(class(reviews$label))

cat("\nLabel levels:\n")
print(levels(reviews$label))

cat("\nLabel distribution:\n")
print(table(reviews$label))

# Check for invalid labels
if (any(is.na(reviews$label))) {
  stop(
    "Some labels are NA or invalid. ",
    "Labels must be exactly 'fake' or 'genuine'."
  )
}


# ============================================================
# 8. REMOVE EMPTY REVIEWS
# ============================================================

reviews <- reviews[
  !is.na(reviews$review) &
    reviews$review != "",
]

rownames(reviews) <- NULL


# ============================================================
# 9. BASIC DATA EXPLORATION
# ============================================================

cat("\n================ BASIC STATISTICS ================\n")

cat("\nMissing values:\n")
print(colSums(is.na(reviews)))

cat("\nDuplicate rows:\n")
print(sum(duplicated(reviews)))


# ============================================================
# 10. CLEAN TEXT FOR NLP
# ============================================================

reviews$clean_review <- reviews$review %>%
  str_to_lower() %>%
  str_replace_all("[^a-zA-Z\\s]", " ") %>%
  str_squish()


# ============================================================
# 11. TOKENIZATION
# ============================================================

tokens <- reviews %>%
  select(review_id, label, clean_review) %>%
  unnest_tokens(
    word,
    clean_review
  )


# ============================================================
# 12. REMOVE STOP WORDS
# ============================================================

data("stop_words")

tokens_clean <- tokens %>%
  anti_join(
    stop_words,
    by = "word"
  )


# ============================================================
# 13. WORD FREQUENCY ANALYSIS
# ============================================================

word_frequency <- tokens_clean %>%
  count(word, sort = TRUE)

cat("\n================ TOP 20 WORDS ================\n")
print(head(word_frequency, 20))


# ============================================================
# 14. SENTIMENT ANALYSIS
# ============================================================

reviews$sentiment <- syuzhet::get_sentiment(
  reviews$review,
  method = "syuzhet"
)

# Convert sentiment to numeric explicitly
reviews$sentiment <- as.numeric(
  reviews$sentiment
)


# ============================================================
# 15. SENTIMENT CATEGORY
# ============================================================

reviews$sentiment_category <- case_when(
  reviews$sentiment > 0 ~ "Positive",
  reviews$sentiment < 0 ~ "Negative",
  TRUE ~ "Neutral"
)

reviews$sentiment_category <- factor(
  reviews$sentiment_category,
  levels = c(
    "Negative",
    "Neutral",
    "Positive"
  )
)


# ============================================================
# 16. FEATURE ENGINEERING
# ============================================================

# Review length
reviews$review_length <- nchar(
  reviews$review
)

# Word count
reviews$word_count <- str_count(
  str_squish(reviews$review),
  "\\S+"
)

# Exclamation count
reviews$exclamation_count <- str_count(
  reviews$review,
  "!"
)

# Question mark count
reviews$question_mark_count <- str_count(
  reviews$review,
  "\\?"
)


# ============================================================
# 17. REPEATED WORD COUNT
# ============================================================

count_repeated_words <- function(text) {
  
  words <- unlist(
    str_split(
      str_to_lower(text),
      "\\s+"
    )
  )
  
  words <- words[
    words != ""
  ]
  
  words <- str_replace_all(
    words,
    "[^a-z]",
    ""
  )
  
  words <- words[
    words != ""
  ]
  
  if (length(words) == 0) {
    return(0)
  }
  
  word_counts <- table(words)
  
  sum(word_counts > 1)
}


reviews$repeated_word_count <- sapply(
  reviews$review,
  count_repeated_words
)


# ============================================================
# 18. CAPITAL WORD COUNT
# ============================================================

count_capital_words <- function(text) {
  
  words <- unlist(
    str_split(
      text,
      "\\s+"
    )
  )
  
  words <- words[
    words != ""
  ]
  
  sum(
    str_detect(
      words,
      "^[A-Z]{2,}$"
    )
  )
}


reviews$capital_word_count <- sapply(
  reviews$review,
  count_capital_words
)


# ============================================================
# 19. UNIQUE WORD RATIO
# ============================================================

calculate_unique_ratio <- function(text) {
  
  words <- unlist(
    str_split(
      str_to_lower(text),
      "\\s+"
    )
  )
  
  words <- words[
    words != ""
  ]
  
  if (length(words) == 0) {
    return(0)
  }
  
  length(unique(words)) / length(words)
}


reviews$unique_word_ratio <- sapply(
  reviews$review,
  calculate_unique_ratio
)


# ============================================================
# 20. AVERAGE WORD LENGTH
# ============================================================

calculate_average_word_length <- function(text) {
  
  words <- unlist(
    str_split(
      str_squish(text),
      "\\s+"
    )
  )
  
  words <- words[
    words != ""
  ]
  
  if (length(words) == 0) {
    return(0)
  }
  
  mean(
    nchar(words)
  )
}


reviews$avg_word_length <- sapply(
  reviews$review,
  calculate_average_word_length
)


# ============================================================
# 21. CHECK FEATURES
# ============================================================

cat("\n================ FEATURE DATA ================\n")

print(
  reviews[
    ,
    c(
      "review",
      "rating",
      "label",
      "sentiment",
      "review_length",
      "word_count",
      "exclamation_count",
      "repeated_word_count",
      "capital_word_count",
      "unique_word_ratio",
      "avg_word_length",
      "question_mark_count"
    )
  ]
)


# ============================================================
# 22. FEATURE SUMMARY
# ============================================================

feature_columns <- c(
  "review_length",
  "word_count",
  "exclamation_count",
  "repeated_word_count",
  "capital_word_count",
  "unique_word_ratio",
  "avg_word_length",
  "question_mark_count",
  "sentiment"
)

cat("\n================ FEATURE SUMMARY ================\n")

print(
  summary(
    reviews[
      ,
      feature_columns
    ]
  )
)


# ============================================================
# 23. FIGURE 3.1
# DISTRIBUTION OF FAKE AND GENUINE REVIEWS
# ============================================================

p1 <- ggplot(
  reviews,
  aes(
    x = label,
    fill = label
  )
) +
  geom_bar(
    color = "black"
  ) +
  scale_fill_manual(
    values = c(
      "fake" = "#E74C3C",
      "genuine" = "#2E86C1"
    )
  ) +
  labs(
    title = "Distribution of Fake and Genuine Reviews",
    x = "Review Type",
    y = "Number of Reviews"
  ) +
  theme_minimal() +
  theme(
    legend.position = "none"
  )

print(p1)

ggsave(
  "review_distribution_colored.png",
  p1,
  width = 8,
  height = 5,
  dpi = 300
)


# ============================================================
# 24. FIGURE 3.2
# REVIEW LENGTH BY REVIEW TYPE
# ============================================================

p2 <- ggplot(
  reviews,
  aes(
    x = label,
    y = review_length,
    fill = label
  )
) +
  geom_boxplot() +
  scale_fill_manual(
    values = c(
      "fake" = "#E74C3C",
      "genuine" = "#2E86C1"
    )
  ) +
  labs(
    title = "Review Length by Review Type",
    x = "Review Type",
    y = "Review Length"
  ) +
  theme_minimal() +
  theme(
    legend.position = "none"
  )

print(p2)

ggsave(
  "review_length_by_type.png",
  p2,
  width = 8,
  height = 5,
  dpi = 300
)


# ============================================================
# 25. FIGURE 3.3
# SENTIMENT SCORE BY REVIEW TYPE
# ============================================================

p3 <- ggplot(
  reviews,
  aes(
    x = label,
    y = sentiment,
    fill = label
  )
) +
  geom_boxplot() +
  scale_fill_manual(
    values = c(
      "fake" = "#E74C3C",
      "genuine" = "#2E86C1"
    )
  ) +
  labs(
    title = "Sentiment Score by Review Type",
    x = "Review Type",
    y = "Sentiment Score"
  ) +
  theme_minimal() +
  theme(
    legend.position = "none"
  )

print(p3)

ggsave(
  "sentiment_score_by_type.png",
  p3,
  width = 8,
  height = 5,
  dpi = 300
)


# ============================================================
# 26. FIGURE 3.4
# EXCLAMATION COUNT BY REVIEW TYPE
# ============================================================

p4 <- ggplot(
  reviews,
  aes(
    x = label,
    y = exclamation_count,
    fill = label
  )
) +
  geom_boxplot() +
  scale_fill_manual(
    values = c(
      "fake" = "#E74C3C",
      "genuine" = "#2E86C1"
    )
  ) +
  labs(
    title = "Exclamation Count by Review Type",
    x = "Review Type",
    y = "Exclamation Count"
  ) +
  theme_minimal() +
  theme(
    legend.position = "none"
  )

print(p4)

ggsave(
  "exclamation_count_by_type.png",
  p4,
  width = 8,
  height = 5,
  dpi = 300
)


# ============================================================
# 27. TRAIN-TEST SPLIT
# ============================================================

set.seed(123)

train_index <- sample(
  seq_len(nrow(reviews)),
  size = floor(0.80 * nrow(reviews))
)

train_data <- reviews[
  train_index,
]

test_data <- reviews[
  -train_index,
]

# Make absolutely sure label is a factor
train_data$label <- factor(
  train_data$label,
  levels = c("genuine", "fake")
)

test_data$label <- factor(
  test_data$label,
  levels = c("genuine", "fake")
)


# ============================================================
# 28. TRAINING / TESTING DISTRIBUTION
# ============================================================

cat("\n================ TRAINING DATA ================\n")
print(dim(train_data))
print(table(train_data$label))

cat("\n================ TESTING DATA ================\n")
print(dim(test_data))
print(table(test_data$label))


# ============================================================
# 29. RANDOM FOREST MODEL
# ============================================================

set.seed(123)

rf_model <- randomForest(
  
  label ~
    review_length +
    word_count +
    exclamation_count +
    repeated_word_count +
    capital_word_count +
    unique_word_ratio +
    avg_word_length +
    question_mark_count +
    sentiment,
  
  data = train_data,
  
  ntree = 100,
  
  importance = TRUE
)


# ============================================================
# 30. DISPLAY RANDOM FOREST MODEL
# ============================================================

cat("\n================ RANDOM FOREST MODEL ================\n")

print(rf_model)


# ============================================================
# 31. PREDICT TEST DATA
# ============================================================

predictions <- predict(
  rf_model,
  newdata = test_data
)

# Ensure prediction factor levels match
predictions <- factor(
  predictions,
  levels = c("genuine", "fake")
)


# ============================================================
# 32. CONFUSION MATRIX
# ============================================================

confusion_matrix <- table(
  Actual = test_data$label,
  Predicted = predictions
)

cat("\n================ CONFUSION MATRIX ================\n")

print(confusion_matrix)


# ============================================================
# 33. CONFUSION MATRIX HEATMAP
# ============================================================

cm_df <- as.data.frame(
  confusion_matrix
)

p5 <- ggplot(
  cm_df,
  aes(
    x = Predicted,
    y = Actual,
    fill = Freq
  )
) +
  geom_tile(
    color = "white"
  ) +
  geom_text(
    aes(
      label = Freq
    ),
    size = 7
  ) +
  scale_fill_gradient(
    low = "#D6EAF8",
    high = "#1F618D"
  ) +
  labs(
    title = "Confusion Matrix - Fake Review Detection",
    x = "Predicted Class",
    y = "Actual Class"
  ) +
  theme_minimal()

print(p5)

ggsave(
  "confusion_matrix_heatmap.png",
  p5,
  width = 7,
  height = 6,
  dpi = 300
)


# ============================================================
# 34. CALCULATE PERFORMANCE METRICS
# ============================================================

tp <- confusion_matrix["fake", "fake"]

fp <- confusion_matrix["genuine", "fake"]

fn <- confusion_matrix["fake", "genuine"]

tn <- confusion_matrix["genuine", "genuine"]


accuracy <- (
  tp + tn
) / sum(confusion_matrix)


precision <- ifelse(
  (tp + fp) == 0,
  0,
  tp / (tp + fp)
)


recall <- ifelse(
  (tp + fn) == 0,
  0,
  tp / (tp + fn)
)


f1_score <- ifelse(
  (precision + recall) == 0,
  0,
  2 * precision * recall /
    (precision + recall)
)


cat("\n================ MODEL PERFORMANCE ================\n")

cat(
  "Accuracy:",
  round(accuracy, 4),
  "\n"
)

cat(
  "Precision:",
  round(precision, 4),
  "\n"
)

cat(
  "Recall:",
  round(recall, 4),
  "\n"
)

cat(
  "F1-Score:",
  round(f1_score, 4),
  "\n"
)


# ============================================================
# 35. PERFORMANCE TABLE
# ============================================================

performance_table <- data.frame(
  Metric = c(
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score"
  ),
  
  Score = c(
    accuracy,
    precision,
    recall,
    f1_score
  )
)

performance_table$Percentage <- round(
  performance_table$Score * 100,
  2
)

cat("\n================ PERFORMANCE TABLE ================\n")

print(performance_table)


# ============================================================
# 36. FEATURE IMPORTANCE
# ============================================================

importance_values <- importance(
  rf_model
)

importance_df <- data.frame(
  Feature = rownames(
    importance_values
  ),
  
  MeanDecreaseAccuracy =
    importance_values[
      ,
      "MeanDecreaseAccuracy"
    ],
  
  MeanDecreaseGini =
    importance_values[
      ,
      "MeanDecreaseGini"
    ]
)


importance_df <- importance_df %>%
  arrange(
    desc(MeanDecreaseGini)
  )


cat("\n================ FEATURE IMPORTANCE ================\n")

print(importance_df)


# ============================================================
# 37. FIGURE 3.7
# RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

p7 <- ggplot(
  importance_df,
  aes(
    x = reorder(
      Feature,
      MeanDecreaseGini
    ),
    y = MeanDecreaseGini,
    fill = MeanDecreaseGini
  )
) +
  geom_col() +
  coord_flip() +
  scale_fill_gradient(
    low = "#AED6F1",
    high = "#1A5276"
  ) +
  labs(
    title = "Random Forest Feature Importance",
    x = "Feature",
    y = "Mean Decrease in Gini"
  ) +
  theme_minimal() +
  theme(
    legend.position = "none"
  )

print(p7)

ggsave(
  "feature_importance.png",
  p7,
  width = 9,
  height = 6,
  dpi = 300
)


# ============================================================
# 38. CORRELATION ANALYSIS
# ============================================================

correlation_data <- reviews[
  ,
  feature_columns
]

correlation_matrix <- cor(
  correlation_data,
  use = "complete.obs"
)


# ============================================================
# 39. FIGURE 3.6
# CORRELATION HEATMAP
# ============================================================

png(
  "correlation_heatmap.png",
  width = 900,
  height = 700
)

corrplot(
  correlation_matrix,
  method = "color",
  type = "upper",
  addCoef.col = "black",
  tl.col = "black",
  tl.srt = 45,
  number.cex = 0.7
)

dev.off()


# Display correlation plot in RStudio
corrplot(
  correlation_matrix,
  method = "color",
  type = "upper",
  addCoef.col = "black",
  tl.col = "black",
  tl.srt = 45,
  number.cex = 0.7
)


# ============================================================
# 40. ROC CURVE AND AUC
# ============================================================

test_probabilities <- predict(
  rf_model,
  newdata = test_data,
  type = "prob"
)

roc_curve <- roc(
  response = test_data$label,
  predictor = test_probabilities[, "fake"],
  levels = c("genuine", "fake"),
  direction = "<"
)

auc_value <- auc(
  roc_curve
)

cat("\n================ ROC / AUC ================\n")

cat(
  "AUC:",
  round(
    as.numeric(auc_value),
    4
  ),
  "\n"
)


# ============================================================
# 41. FIGURE 3.8
# ROC CURVE
# ============================================================

png(
  "roc_curve.png",
  width = 800,
  height = 600
)

plot(
  roc_curve,
  main = "ROC Curve - Fake Review Detection",
  col = "#2E86C1",
  lwd = 3
)

abline(
  a = 0,
  b = 1,
  lty = 2,
  col = "gray"
)

legend(
  "bottomright",
  legend = paste(
    "AUC =",
    round(
      as.numeric(auc_value),
      2
    )
  ),
  bty = "n"
)

dev.off()


# Display ROC curve
plot(
  roc_curve,
  main = "ROC Curve - Fake Review Detection",
  col = "#2E86C1",
  lwd = 3
)

abline(
  a = 0,
  b = 1,
  lty = 2,
  col = "gray"
)

legend(
  "bottomright",
  legend = paste(
    "AUC =",
    round(
      as.numeric(auc_value),
      2
    )
  ),
  bty = "n"
)


# ============================================================
# 42. NEW UNSEEN REVIEWS
# ============================================================

new_reviews <- data.frame(
  
  review = c(
    "Amazing amazing amazing hotel!!! Best hotel ever!!!",
    "The room was clean and the staff was helpful.",
    "Excellent service!!! Wonderful!!! Amazing!!!",
    "The check-in process was slightly slow but the room was comfortable."
  )
  
)


# ============================================================
# 43. FEATURE EXTRACTION FOR NEW REVIEWS
# ============================================================

new_reviews$review_length <- nchar(
  new_reviews$review
)

new_reviews$word_count <- str_count(
  str_squish(new_reviews$review),
  "\\S+"
)

new_reviews$exclamation_count <- str_count(
  new_reviews$review,
  "!"
)

new_reviews$question_mark_count <- str_count(
  new_reviews$review,
  "\\?"
)

new_reviews$repeated_word_count <- sapply(
  new_reviews$review,
  count_repeated_words
)

new_reviews$capital_word_count <- sapply(
  new_reviews$review,
  count_capital_words
)

new_reviews$unique_word_ratio <- sapply(
  new_reviews$review,
  calculate_unique_ratio
)

new_reviews$avg_word_length <- sapply(
  new_reviews$review,
  calculate_average_word_length
)

new_reviews$sentiment <- syuzhet::get_sentiment(
  new_reviews$review,
  method = "syuzhet"
)

new_reviews$sentiment <- as.numeric(
  new_reviews$sentiment
)


# ============================================================
# 44. PREDICT NEW REVIEWS
# ============================================================

new_predictions <- predict(
  rf_model,
  newdata = new_reviews
)


# ============================================================
# 45. PREDICTION PROBABILITIES
# ============================================================

new_probabilities <- predict(
  rf_model,
  newdata = new_reviews,
  type = "prob"
)


# ============================================================
# 46. NEW REVIEW RESULTS
# ============================================================

new_results <- data.frame(
  
  Review = new_reviews$review,
  
  Prediction = as.character(
    new_predictions
  ),
  
  Fake_Probability = round(
    new_probabilities[, "fake"],
    4
  ),
  
  Genuine_Probability = round(
    new_probabilities[, "genuine"],
    4
  )
)


cat("\n================ NEW REVIEW PREDICTIONS ================\n")

print(new_results)


# ============================================================
# 47. SAVE RANDOM FOREST MODEL
# ============================================================

saveRDS(
  rf_model,
  "fake_review_random_forest_model.rds"
)

cat(
  "\nRandom Forest model saved successfully.\n"
)


# ============================================================
# 48. SAVE RESULTS
# ============================================================

write.csv(
  performance_table,
  "model_performance.csv",
  row.names = FALSE
)

write.csv(
  importance_df,
  "feature_importance_results.csv",
  row.names = FALSE
)

write.csv(
  new_results,
  "new_review_predictions.csv",
  row.names = FALSE
)


# ============================================================
# 49. SAVE FINAL DATASET
# ============================================================

write.csv(
  reviews,
  "fake_review_feature_dataset.csv",
  row.names = FALSE
)


# ============================================================
# 50. FINAL SUMMARY
# ============================================================

cat("\n============================================================\n")
cat("          FAKE REVIEW DETECTION PROJECT COMPLETED\n")
cat("============================================================\n")

cat(
  "\nTotal Reviews:",
  nrow(reviews),
  "\n"
)

cat(
  "Fake Reviews:",
  sum(reviews$label == "fake"),
  "\n"
)

cat(
  "Genuine Reviews:",
  sum(reviews$label == "genuine"),
  "\n"
)

cat(
  "Training Reviews:",
  nrow(train_data),
  "\n"
)

cat(
  "Testing Reviews:",
  nrow(test_data),
  "\n"
)

cat(
  "Accuracy:",
  round(accuracy * 100, 2),
  "%\n"
)

cat(
  "Precision:",
  round(precision * 100, 2),
  "%\n"
)

cat(
  "Recall:",
  round(recall * 100, 2),
  "%\n"
)

cat(
  "F1-Score:",
  round(f1_score * 100, 2),
  "%\n"
)

cat(
  "AUC:",
  round(
    as.numeric(auc_value),
    2
  ),
  "\n"
)

cat("\nProject files and graphs have been saved.\n")

cat("============================================================\n")
