from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from train import  Y_test
from predict import lr_predictions, rf_predictions


print("Classification Report:")
print(classification_report(Y_test, lr_predictions))

print("Confusion Matrix:")
print(confusion_matrix(Y_test, lr_predictions))

print("Accuracy Score:")
print(accuracy_score(Y_test, lr_predictions))

print("Random Forest Classification Report:")
print(classification_report(Y_test, rf_predictions))

print("Random Forest Confusion Matrix:")
print(confusion_matrix(Y_test, rf_predictions))

print("Random Forest Accuracy Score:")
print(accuracy_score(Y_test, rf_predictions))