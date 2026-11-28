import pymongo as pym 
from langchain.tools import tool
from typing import Optional 
from dotenv import load_dotenv 
import os 
from datetime import datetime 

load_dotenv()

@tool 
def GetCurrentDate():
    """
    Get Current date
    Args:
        None
    Returns:
        date
    """
    return datetime.now().date()

@tool
def QueryProductDatabase(date: Optional[str] = None,
                               DateLess: bool | None = False,
                               ItemName: Optional[str] = None,
                               IsDefective: bool | None = None,
                                 DefectPercent: Optional[float] = None,
                                 DefectPercentLess: bool | None = False):
    """ 
    Find entries from a table which match the required conditions regarding various products and their info
    Args:
        date: date from or before which you want the records for (string) ("%Y-%m-%d" format)
        DateLess: if date parameter is provided, then data to be pulled before or after the provided date (bool) 
        ItemName: name of the item for which you want to pull records for (string) where names can be [Bottle, Grid, Metal nut, Screw, Zipper, Cable, Wood]
        IsDefective: True or False, if you require records for Items which are defective (bool)
        DefectPercent: Percentage of defective pixels in the image (float)
        DefectPercentLess: if DefectPercent is provided, then data to be pulled with more or less than the provided DefectPercent value (bool)
    Returns: 
        results: list or str
    """
    client=pym.MongoClient(os.environ['MONGODB_URL'])
    db = client['SmartDefectInspection']
    collection1 = db.manufacturing_line 

    query = {}

    if date is not None:
        date = datetime.strptime(date,"%Y-%m-%d")
        if DateLess == True:
            query['Date'] = {'$lte': date} 
        else:
            query['Date'] = {'$gte':date}

    if ItemName is not None:
        query['ItemName'] = str(ItemName).title()

    if IsDefective is not None:
        query['IsDefective'] = IsDefective

    if DefectPercent is not None:
        if DefectPercentLess == True:
            query['PercentageOfDefectivePixels'] = {'$lte': float(DefectPercent)}
        else:
            query['PercentageOfDefectivePixels'] = {'$gte': float(DefectPercent)}

    results = list(collection1.find(query))

    if results is None:
        return 'No records found'
    else:
        return results


