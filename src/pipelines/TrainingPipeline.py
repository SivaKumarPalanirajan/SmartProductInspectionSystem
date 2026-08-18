from src.training.trainer import Trainer 
from src.utils.common import logger 

if __name__ == "__main__":
    obj1 = Trainer()
    logger.info('--------------------------------------  Training Started  --------------------------------------')
    obj1.train()
    logger.info('--------------------------------------  Training Stopped  --------------------------------------')
