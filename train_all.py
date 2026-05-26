# Train All ML Models
# Created by Arnav Roy
# ──────────────────────────────────

from main import DiseasePrediction

if __name__ == "__main__":
    models = ['decision_tree', 'random_forest', 'mnb', 'gradient_boost']
    
    for model_name in models:
        print(f"\n==========================================")
        print(f"Training Model: {model_name}...")
        print(f"==========================================")
        
        try:
            # Instantiate and train the model
            dp = DiseasePrediction(model_name=model_name)
            dp.train_model()
            
            # Evaluate model
            test_accuracy, clf_report = dp.make_prediction(saved_model_name=model_name)
            print(f"Model {model_name} Test Accuracy: {test_accuracy}")
        except Exception as e:
            print(f"Error training {model_name}: {e}")
            
    print("\nAll models trained and saved successfully!")
