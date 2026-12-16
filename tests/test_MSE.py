from src.mini_ml.metrics import MSE

def main() -> None:
    #Test with 1D array
    y_true_1D = [1,2,3,4]
    y_pred_1D = [5,6,7,8]
    print(MSE(y_pred_1D, y_true_1D))
    
    #Test with 2D array 
    y_true_2D = [[1,2],[3,4]]
    y_pred_2D = [[5,6],[7,8]]
    print(MSE(y_pred_2D, y_true_2D))
    
if __name__ == "__main__":
    main()