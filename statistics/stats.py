# Libraries Used
import pandas
import numpy
from scipy.stats import t, norm
import matplotlib.pyplot as plt
import os

# Folder of this script, so it can be run from any working directory
HERE = os.path.dirname(os.path.abspath(__file__))

# Constants
BASELINE = 64 / 114
BASELINE_BAL = 0.5
PERMUTATIONS = 10000
PAPER_ACCURACY = 0.93




def calculation():
    df = pandas.read_csv(os.path.join(HERE, '..', 'results', 'fold_scores.csv'))

    head = df.head()
    shape = df.shape

    print("\n")
    print("--------------------------------------------------")
    

    print("Head of the Fold Scores:")
    print(head)
    print("Shape of the Data:")
    print(shape)
    print("Information about the fold scores data:")
    df.info()

    print("\n")
    print("--------------------------------------------------")

    # Filter Data
    filtered_df = df[(df['model'] == "svm_kbest") & (df["feature_set"] == "all")]

    filtered_shape = filtered_df.shape
    print("Shape of the Filtered Data:")
    print(filtered_shape)

    print("\n")
    print("--------------------------------------------------")

    # Part 1 - Balanced Accuracy Scores against Chance

    # Calculations
    num_of_scores = len(filtered_df)
    mean_bal_acc = sample_mean(filtered_df['bal_acc'])
    std_dev_bal_acc = sample_deviation(filtered_df['bal_acc'])
    var_bal_acc = sample_variance(filtered_df['bal_acc'])
    test_data = filtered_df['n_test'].mean()
    train_data = 114 - test_data
    ratio = train_test_ratio(train_data, test_data)
    standard_error_bal_acc = standard_error(std_dev_bal_acc, num_of_scores)
    corrected_standard_error_bal_acc = corrected_standard_error(var_bal_acc, ratio, num_of_scores)
    dg_freedom = degrees_of_freedom(num_of_scores)
    critical_value = critical_value_95(dg_freedom)
    lower_bound_bal_acc, upper_bound_bal_acc = ci_se(mean_bal_acc, standard_error_bal_acc, critical_value)
    lower_bound_bal_acc_corrected, upper_bound_bal_acc_corrected = ci_corrected(mean_bal_acc, corrected_standard_error_bal_acc, critical_value)
    width = width_of_interval(lower_bound_bal_acc_corrected, upper_bound_bal_acc_corrected)
    contains = contains_benchmark(lower_bound_bal_acc_corrected, upper_bound_bal_acc_corrected, BASELINE_BAL)
    if contains:
        output = "Yes"
    else:
        output = "No"   
    t_statistic_bal_acc = t_statistic(mean_bal_acc, 0.5, corrected_standard_error_bal_acc)
    p_value = one_sided_p_value(t_statistic_bal_acc, dg_freedom, "above")
    difference = mean_bal_acc - BASELINE_BAL

    # Print Results
    print("Balance Accuracy Report:")
    print(f"Number of Scores: {num_of_scores}")
    print(f"Mean Balanced Accuracy: {mean_bal_acc:.5f}")
    print(f"Standard Deviation: {std_dev_bal_acc:.5f}")
    print(f"Variance: {var_bal_acc:.5f}")
    print(f"Average Test Set Size (n2): {test_data:.5f}")
    print(f"Average Train Set Size (n1): {train_data:.5f}")
    print(f"Train-Test Ratio: {ratio:.5f}")
    print(f"Standard Error: {standard_error_bal_acc:.5f}")
    print(f"Corrected Standard Error: {corrected_standard_error_bal_acc:.5f}")
    print(f"Degrees of Freedom: {dg_freedom}")
    print(f"Critical Value (95% CI): {critical_value: .5f}")
    print(f"95% CI (Standard Error): ({lower_bound_bal_acc:.5f}, {upper_bound_bal_acc:.5f})")
    print(f"95% CI (Corrected Standard Error): ({lower_bound_bal_acc_corrected:.5f}, {upper_bound_bal_acc_corrected:.5f})")
    print(f"Width of Interval: {width:.5f}")
    print(f"Corrected Interval contains the benchmark (0.50): {output}")
    print(f"t-statistic: {t_statistic_bal_acc:.5f}")
    print(f"p-value: {p_value:.5f}")
    print(f"Gap From Chance (0.50) to Score: {difference:.5f}")

    print("\n")
    print("--------------------------------------------------")

    # Error Plot - Standard Error
    errorbar_plot(mean_bal_acc, upper_bound_bal_acc, lower_bound_bal_acc, upper_bound_bal_acc_corrected, lower_bound_bal_acc_corrected, BASELINE_BAL)

    # Part 2 - Checking Chance with 10000 Permutations

    # Calculations
    string = os.path.join(HERE, '..', f"results_perm{PERMUTATIONS}", "permutation.csv")
    df_10000permutations = pandas.read_csv(string)

    observed_score = df_10000permutations['observed'].iloc[0]

    filtered_df_10000permutations = df_10000permutations[(df_10000permutations['null_bal_acc'])>= (df_10000permutations['observed'])]

    num_of_scores_perm = len(filtered_df_10000permutations)

    p_value_perm = (num_of_scores_perm + 1) / (PERMUTATIONS + 1)

    confidence = 0.95
    z =  norm.ppf(1 - (1 - confidence) / 2)

    standard_error_perm = numpy.sqrt(p_value_perm * (1 - p_value_perm) / PERMUTATIONS)

    mean_bal_acc_perm = sample_mean(df_10000permutations['null_bal_acc'])
    standard_deviation_perm = sample_deviation(df_10000permutations['null_bal_acc'])
    variance_perm = sample_variance(df_10000permutations['null_bal_acc'])

    lower = p_value_perm - (z * standard_error_perm)
    upper = p_value_perm + (z * standard_error_perm)

    if lower > 0.05:
        output_perm = "Not Significant"
    elif upper < 0.05:
        output_perm = "Significant"
    else:
        output_perm = "Borderline"

    # Print Results
    print("Shuffled Random Test")
    print("10000 Permutations Report")

    print(f"Number of Permutations above or equal to our model: {num_of_scores_perm}")
    print(f"Observed Score from Model: {observed_score:.5f}")
    print(f"Mean Balanced Accuracy (Luck Scores): {mean_bal_acc_perm:.5f}")
    print(f"Standard Deviation (Luck Scores): {standard_deviation_perm:.5f}")
    print(f"Variance (Luck Scores): {variance_perm:.5f}")
    print(f"p-value: {p_value_perm:.5f}")
    print(f"Standard Error of p: {standard_error_perm:.5f}")
    print(f"95% CI for p (Monte Carlo): ({lower:.5f}, {upper:.5f})")
    print(f"Significance: {output_perm}")

    # Histogram
    histogram_permutations(df_10000permutations, mean_bal_acc)

    print("\n")
    print("--------------------------------------------------")


    # Part 3 - Plain Accuracy Scores against 93%  
    
    # Calculation
    mean_acc = sample_mean(filtered_df['acc'])
    std_dev_acc = sample_deviation(filtered_df['acc'])
    var_acc = sample_variance(filtered_df['acc'])
    standard_error_acc = standard_error(std_dev_acc, len(filtered_df['acc']))
    corrected_standard_error_acc = corrected_standard_error(var_acc, ratio, len(filtered_df['acc']))
    lower_bound_acc, upper_bound_acc = ci_corrected(mean_acc, corrected_standard_error_acc, critical_value)
    width_acc = width_of_interval(lower_bound_acc, upper_bound_acc)
    contains_benchmark_acc = contains_benchmark(lower_bound_acc, upper_bound_acc, PAPER_ACCURACY)
    t_statistic_acc = t_statistic(mean_acc, PAPER_ACCURACY, corrected_standard_error_acc)
    p_value_acc = one_sided_p_value(t_statistic_acc, dg_freedom, "below")
    paper_compare = mean_acc - PAPER_ACCURACY
    baseline_compare = mean_acc - BASELINE

    if contains_benchmark_acc:
        output_acc = "Yes"
    else:
        output_acc = "No"

    # Print Results
    print("Plain Accuracy Report:")

    print(f"Number of Scores: {len(filtered_df['acc'])}")
    print(f"Mean Accuracy: {mean_acc:.5f}")
    print(f"Standard Deviation: {std_dev_acc:.5f}")
    print(f"Variance: {var_acc:.5f}")
    print(f"Standard Error: {standard_error_acc:.5f}")
    print(f"Corrected Standard Error: {corrected_standard_error_acc:.5f}")
    print(f"95% Confidence Interval: ({lower_bound_acc:.5f}, {upper_bound_acc:.5f})")
    print(f"Width of Interval: {width_acc:.5f}")
    print(f"Interval contains the 93% (as the paper): {output_acc}")
    print(f"t-statistic: {t_statistic_acc:.5f}")
    print(f"p-value: {p_value_acc}")
    print(f"Difference between our mean accuracy and the paper's accuracy: {paper_compare:.5f}")
    print(f"Difference between our mean accuracy and the baseline accuracy: {baseline_compare:.5f}")

    print("\n")
    print("--------------------------------------------------")

    # Plots
    errorbar_plot_part3(mean_acc, lower_bound_acc, upper_bound_acc, BASELINE)

    # Part 4 - SVM_kbest vs SVM_nosel

    # Calculation
    svm_kbest = df[(df['model'] == "svm_kbest") & (df["feature_set"] == "all")]
    svm_nosel = df[(df['model'] == "svm_nosel") & (df["feature_set"] == "all")]
    svm_all = df[((df['model'] == "svm_kbest") | (df['model'] == "svm_nosel")) & (df["feature_set"] == "all")]

    try:
        if len(svm_kbest) == len(svm_nosel):
            print(f"Number of Fold Scores: {len(svm_kbest)}")
            sum_folds = len(svm_kbest)
        else:
            raise ValueError("Number of Fold must be equal")

    except ValueError as err:
        print(f"Error: {err}")

    list_of_difference = []

    for i in range(len(svm_kbest)):
        # print(i)

        x = svm_kbest['bal_acc'].iloc[i]
        y = svm_nosel['bal_acc'].iloc[i]

        diff = y - x

        list_of_difference.append(diff)

    mean_difference = sample_mean(list_of_difference)
    deviation_difference = sample_deviation(list_of_difference)
    variance_difference = sample_variance(list_of_difference)
    standard_error_difference = standard_error(deviation_difference, sum_folds)
    corrected_standard_errror_difference = corrected_standard_error(variance_difference, ratio, sum_folds)
    dg_freedom_diff = degrees_of_freedom(sum_folds)
    t_difference = t_statistic(mean_difference, 0, corrected_standard_errror_difference)
    critical_value_difference = critical_value_95(dg_freedom_diff)
    one_tail_diff = one_sided_p_value(abs(t_difference), dg_freedom_diff, "above")
    p_value_diff = 2 * one_tail_diff
    reject = one_tail_diff < 0.025
    lower_bound_difference, upper_bound_difference = ci_corrected(mean_difference, corrected_standard_errror_difference, critical_value_difference)
    width_diff = width_of_interval(lower_bound_difference, upper_bound_difference)
    contains_0 = contains_benchmark(lower_bound_difference, upper_bound_difference, 0)

    if reject:
        decision_difference = "Reject H0"
    else:
        decision_difference = "Fail to Reject H0"

    # Print Results
    print("SVM_nosel vs SVM_kbest Report:")
    print(f"Mean Difference (nosel - kbest): {mean_difference:.5f}")
    print(f"Standard Deviation: {deviation_difference:.5f}")
    print(f"Variance: {variance_difference:.5f}")
    print(f"Standard Error: {standard_error_difference:.5f}")
    print(f"Corrected Standard Error: {corrected_standard_errror_difference:.5f}")
    print(f"Degrees of Freedom: {dg_freedom_diff}")
    print(f"Critical Value (95%): {critical_value_difference:.5f}")
    print(f"t-statistic: {t_difference:.5f}")
    print(f"One-tail area: {one_tail_diff:.5f}")
    print(f"Two-sided p-value: {p_value_diff:.5f}")
    print(f"Decision (alpha = 0.05): {decision_difference}")
    print(f"95% CI (Corrected Standard Error): ({lower_bound_difference:.5f}, {upper_bound_difference:.5f})")
    print(f"Width of Interval: {width_diff:.5f}")
    print(f"Interval contains 0: {contains_0}")

    print("\n")
    print("--------------------------------------------------")



    




# Sample Mean
def sample_mean(data):
    return numpy.mean(data)

# Sample Deviation
def sample_deviation(data):
    return numpy.std(data, ddof=1)

# Sample Variance
def sample_variance(data):
    return numpy.var(data, ddof=1)

# Train-Test Ratio
def train_test_ratio(train_size, test_size):
    return test_size / train_size

# Standard Errors
def standard_error(deviation, num_of_scores):
    return deviation / numpy.sqrt(num_of_scores)


# Corrected Standard Error
def corrected_standard_error(variance, ratio, num_of_scores):
    return numpy.sqrt((1/num_of_scores + ratio) * variance)

# Degrees of Freedom
def degrees_of_freedom(num_of_scores):
    return num_of_scores - 1

# Critical Value for 95% CI
def critical_value_95(df):
    return t.ppf(0.975, df)

# 95% CI with SE
def ci_se(mean, standard_error, critical_value):
    lower_bound = mean - critical_value * standard_error
    upper_bound = mean + critical_value * standard_error
    return lower_bound, upper_bound

# 95% CI with corrected SE
def ci_corrected(mean, corrected_standard_error, critical_value):
    lower_bound = mean - critical_value * corrected_standard_error
    upper_bound = mean + critical_value * corrected_standard_error
    return lower_bound, upper_bound

# Interval Width
def width_of_interval(lower_bound, upper_bound):
    width = upper_bound - lower_bound
    return width

# Does interval contain benchmark
def contains_benchmark(lower_bound, upper_bound, benchmark):
    return lower_bound <= benchmark <= upper_bound

# T-statistic
def t_statistic(mean, benchmark, corrected_standard_error):
    return (mean - benchmark) / corrected_standard_error

# One-sided p-value 
def one_sided_p_value(t_statistic, df, direction):
    if direction == "above":
        return t.sf(t_statistic, df)
    elif direction == "below":
        return t.cdf(t_statistic, df)

# 10000 Permutations Histogram
def histogram_permutations(df, mean):
    luck_scores = df['null_bal_acc']

    percentile_95 = luck_scores.quantile(0.95)
    max_value = luck_scores.max()

    value_against = df['observed'].iloc[0]
    p_value = df['p_value'].iloc[0]

    plt.figure(figsize=(11, 6))
    plt.hist(luck_scores, bins="fd", alpha=0.7, edgecolor='white')

    plt.axvline(value_against, color='red', linestyle='solid', linewidth=2, label=f'Model\'s Balanced Accuracy (Observed Value): {value_against:.3f}')
    plt.axvline(percentile_95, color='black', linestyle='dashed', linewidth=2, label=f'95th Percentile of null distribution: {percentile_95:.3f}')
    plt.axvspan(value_against, max_value, color='orange', alpha=0.4, label=f'Null scores at or above observed value (p-value: {p_value:.3f})')
    plt.legend(fontsize=12)

    plt.title("Permutation Test - 10,000 Shuffles", fontsize=16)
    plt.xlabel("Balanced Accuracy (shuffled labels)", fontsize=14)
    plt.ylabel("Number of Permutations", fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.ylim(top=650)
    plt.tight_layout()  

    plt.savefig(os.path.join(HERE, 'permutation_histogram.png'), dpi=300)

def errorbar_plot(mean, upper, lower, upper_corrected, lower_corrected, chance):

    plt.figure(figsize=(8, 3))

    plt.errorbar(mean, 1, xerr=[[mean-lower], [upper-mean]], fmt='o', color='blue', capsize=7, elinewidth=2)

    plt.errorbar(mean, 1.2, xerr=[[mean-lower_corrected], [upper_corrected-mean]], fmt='o', color='green', capsize=7, elinewidth=2)

    plt.axvline(chance, color='red', linestyle='solid', linewidth=2, label='Chance\'s Balanced Accuracy: 0.5')

    plt.ylim(0.9, 1.3)
    plt.yticks([1, 1.2], ['Uncorrected 95% CI', 'Corrected 95% CI'])
    plt.xlabel('Balanced Accuracy')
    plt.title('Confidence Intervals for Balanced Accuracy')
    plt.legend()
    plt.tight_layout()

    plt.savefig(os.path.join(HERE, "Part 1 - CI vs Corrected CI.png"), dpi=300)

def errorbar_plot_part3(mean, lower_corrected, upper_corrected, baseline):

    plt.figure(figsize=(8,3))

    plt.errorbar(mean, 1, xerr=[[mean-lower_corrected], [upper_corrected-mean]], fmt='o',
                 color='blue', capsize=7, elinewidth=2, label="Our model: corrected 95% CI")

    plt.scatter(0.93, 1, marker="*", s=200, color="red", label="Paper\'s 93% Accuracy")

    plt.axvline(baseline, color="black", linestyle="dashed", linewidth=2, label=f"Always-Guess Baseline: {baseline:.5f}")

    plt.ylim(0.75, 1.5)
    plt.yticks([1], ['Plain Accuracy'])
    plt.xlabel('Accuracy')
    plt.title('Plain Accuracy vs Paper\'s Reported 93%')
    plt.legend(loc="upper right")
    plt.tight_layout()

    plt.savefig(os.path.join(HERE, "Part 3 - Interval.png"), dpi=300)


def main():
    calculation()


if __name__ == "__main__":
    main()


