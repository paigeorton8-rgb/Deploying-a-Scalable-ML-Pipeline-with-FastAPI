Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

Model Details
This model was developed using a Random Forest Classifier with 100 decision trees. The model predicts whether an individual earns more than $50,000/year. The model was developed using Python and scikit-learn and deployed using FastAPI.

Intended Use
The model is intended for educational purposes and income classification based on census data. 

Training Data
The model was trained using 80% of the provided census dataset. The data was cleaned by removing unnecessary whitespace. Categorical features were processed using one-hot encoding, and income categories were converted into binary values.

Evaluation 
The remaining 20% of the census dataset was used to evaluate the model. The evaluation data was processed using the same encoder fitted on the training data. Model performance was also evaluated across individual categorical features.

The model was evaluated using precision, recall, and F1 score.

Precision
0.7353

Recall
0.6378

F1 Score
0.6831

Model performance varied across categorical groups. Additional performance results can be found in slice_output.txt.


Ethical Considerations
The dataset contains sensitive information, including race, sex, and age. These features may introduce bias into the model. Historical income inequalities may also influence predictions.

Recommendations and Caveats
The dataset may not accurately represent current income trends. Some groups contain less observations, making their metrics less reliable. Possible improvements could include using more recent data, tuning parameters, and performing further bias testing.

