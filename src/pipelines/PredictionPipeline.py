from pathlib import Path 
from src.inferencing.predictor import Predictor 
import argparse  

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--paths',nargs='+',type=str)
    args = parser.parse_args()

    obj1=Predictor()
    results = obj1.inference([Path(path) for path in args.paths])


