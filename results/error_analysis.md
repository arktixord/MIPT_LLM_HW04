Prediction file: `outputs/dev_answers_grpo.jsonl`; dev accuracy: 0.4367 (131/300), answer share: 0.9833

| # | id | expected | got | reason | question (short) |
| --- | --- | --- | --- | --- | --- |
| 1 | d_0001 | 240 | 132 | неверное число | The capacity of Karson's home library is 400 books. If he currently has 120 books, how many more books does he have to buy to make his library 90% full? |
| 2 | d_0002 | 1 | 3 | неверное число | Mary and her two friends agreed to evenly pay for the cost of 2 pounds of chicken. Mary's mother went to the grocery and bought the 2-pound chicken, 3 pounds of beef that cost $4 per pound, and a liter of oil that costs ... |
| 3 | d_0005 | 1200 | 1000 | неверное число | Bill gets paid $20 every hour he works up to a total of 40 hours, after which he gets paid double that amount per hour.  How much does Bill get paid for a 50-hour workweek? |
| 4 | d_0028 | 40 | 39 | неверное число | There is a very large room that has 4 tables, 1 sofa and 2 chairs that have 4 legs each.  There are also 3 tables with 3 legs each, 1 table with 1 leg, and 1 rocking chair with 2 legs.  How many legs are there in the roo... |
| 5 | d_0044 | 375 | 500 | неверное число | A factory manufactures cars with 5 doors. The factory was planning to produce 200 cars but due to metal shortages, they decreased the production by 50 cars. Due to a pandemic, they also had to cut production by another 5... |

### Error 1 (d_0001)
Question: The capacity of Karson's home library is 400 books. If he currently has 120 books, how many more books does he have to buy to make his library 90% full?
Expected: 240; got: 132
Answer: Karson's library has a total capacity of 400 books. He currently has 120 books, so the remaining space is 400 - 120 = 280 books. To make the library 90% full, he needs 90% of 280 books, which is 0.9 * 280 = 252 books. The number of additional books he needs to buy is 252 - 120 = 132.  #### 132

### Error 2 (d_0002)
Question: Mary and her two friends agreed to evenly pay for the cost of 2 pounds of chicken. Mary's mother went to the grocery and bought the 2-pound chicken, 3 pounds of beef that cost $4 per pound, and a liter of oil that costs $1. If Mary's mother paid a total of $16 for the grocery, how much should Mary and her two friends pay each for the chicken?
Expected: 1; got: 3
Answer: Mary and her two friends agreed to evenly pay for the cost of 2 pounds of chicken. Since the cost is $4 per pound, the total cost for the chicken is $4 \times 2 = $8. Mary's mother paid a total of $16 for the grocery, which includes the chicken, beef, and oil. To find out how much each person pays, we first determine the cost of the other items. The beef costs $4 \times 3 = $12, and the oil costs $1 \times 1 = $1. The total cost of the other items is $12 + $1 = $13. Since Mary's mother paid $16 for the entire grocery, the cost of the chicken is $16 - $13 = $3. Therefore, each person pays $3 for the chicken.  #### 3

### Error 3 (d_0005)
Question: Bill gets paid $20 every hour he works up to a total of 40 hours, after which he gets paid double that amount per hour.  How much does Bill get paid for a 50-hour workweek?
Expected: 1200; got: 1000
Answer: Bill works 40 hours at $20 per hour, which equals $800. After that, he works 10 more hours at double the rate, so $20 per hour. This means he earns $20 * 10 = $200 for the extra hours. Adding the two amounts together, $800 + $200 = $1000.  #### 1000

### Error 4 (d_0028)
Question: There is a very large room that has 4 tables, 1 sofa and 2 chairs that have 4 legs each.  There are also 3 tables with 3 legs each, 1 table with 1 leg, and 1 rocking chair with 2 legs.  How many legs are there in the room?
Expected: 40; got: 39
Answer: To find the total number of legs, we first count the legs for each object: - 4 tables × 4 legs = 16 legs - 1 sofa × 4 legs = 4 legs - 2 chairs × 4 legs = 8 legs - 3 tables × 3 legs = 9 legs - 1 table × 1 leg = 1 leg - 1 rocking chair × 2 legs = 2 legs  Adding these together: 16 + 4 + 8 + 9 + 1 + 2 = 39.  #### 39

### Error 5 (d_0044)
Question: A factory manufactures cars with 5 doors. The factory was planning to produce 200 cars but due to metal shortages, they decreased the production by 50 cars. Due to a pandemic, they also had to cut production by another 50%. How many doors will the factory produce?
Expected: 375; got: 500
Answer: The original production was 200 cars with 5 doors each, totaling 1000 doors. After the metal shortage, the production decreased by 50 cars, resulting in 150 cars. Since the pandemic cut production by 50%, the new production is 150 divided by 1.5, which equals 100 cars. Each car has 5 doors, so the total number of doors produced is 100 multiplied by 5, which equals 500 doors.  #### 500

## Reward-hack check
Rows with parsed answer: 295; mean reasoning chars before ####: 310.2; answers with <20 reasoning chars: 0
