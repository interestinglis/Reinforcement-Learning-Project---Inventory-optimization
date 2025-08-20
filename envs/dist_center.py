import sys
sys.path.append('../')
# Adds the parent directory to module search path so relative imports like
# `envs.inventory` work when running this file directly.
from envs.inventory import Inventory
# Inventory class loads/holds per-part records for this DC (from CSV via
# `common.file_operations.load_csv_as_dict`).
from common.file_operations import generate_orders
# Generates randomized incoming customer orders based on example CSV rows.
import numpy as np
import gymnasium as gym

class DistCenter(gym.Env):
    # Gym-compatible environment representing a single distribution center.
    def __init__(self, name, invt_path, order_path):
        # Parameters:
        # - name: DC name used to filter inventory rows
        # - invt_path: CSV of starting inventory per DC/part
        # - order_path: CSV of example orders used to generate demand
        self.name = name
        self.invt_path = invt_path
        self.ship_days = 14
        # Slowest mode; longest lead time (cheapest) → 14 days
        self.freight_days = 7
        # Medium mode; 7 days
        self.plane_days = 2
        # Fastest mode; 2 days (expensive)
        self.invt = Inventory(name).load_invt_file(invt_path) 
        # Load starting inventory for this DC only
        self.order_path = order_path          
        self.init_invt_quantities = self.invt.get_invt_quantities()
        # Baseline per-part quantities used for normalization and scaling of actions
        self.action_space = gym.spaces.Box(low = 0, high = np.inf, shape = (len(self.init_invt_quantities) * 3,), dtype = np.float32)
        # Action is a concatenation of 3 vectors (plane/truck/ship), each
        # length = number of parts; values are FRACTIONS of baseline inventory.
        self.pending_refill_orders = np.asarray([[0] * len(self.init_invt_quantities) for _ in range(self.ship_days)]).astype('float64')
        # FIFO queue [days × parts] of scheduled arrivals (fractions of baseline)
        self.observation_shape = ((len(self.pending_refill_orders) * len(self.init_invt_quantities)) + len(self.init_invt_quantities),)
        self.observation_space = gym.spaces.Box(low = 0, high = np.inf, shape = self.observation_shape, dtype = np.float32) 
        # Observation = normalized inventory per part + flattened pending queue
        self.incoming_orders = np.asarray([self.reformat_incoming_orders(generate_orders(self.order_path)) for _ in range(self.ship_days)]).astype('float64')
        # Initialize demand queue for the next `ship_days` days
        self.previous_orders = np.asarray([[0] for _ in range(self.ship_days)]).astype('float64')
        # Rolling history for plotting (demo inset)
        self.invt_history = np.asarray([[0] for _ in range(self.ship_days)]).astype('float64')
        # Rolling first-part inventory history (demo inset)
        self.min_stop_val = .2
        self.max_stop_val = 1.5
        # Episode ends if any normalized inventory < 0.2 or > 1.5
        self.step_count = 0 
        # Step counter for truncation at 1000 steps
        
    def reformat_incoming_orders(self, orders):
        # Map a list of raw order rows into a per-part demand vector, aligned to
        # `self.invt.invt_records.keys()` ordering.
        order_array = [0] * len(self.init_invt_quantities) # Tạo mảng 0 với số lượng phần tử bằng số lượng phần tử trong self.init_invt_quantities
        for idx, part in enumerate(self.invt.invt_records.keys()):
            for order in orders:
                if part == order[3]:
                    order_array[idx] = order[4]
                    
        return order_array
    #Đọc order_array Gồm 4 cột: order_id, order_date, item_id, quantity
    #Lấy item_id trong order_array, tìm index của item_id trong self.invt.invt_records.keys()
    #Lấy quantity trong order_array, gán vào order_array[index]
    #Trả về order_array
    '''
    orders = [
        [2025, 8, 11, 'B200', 15],
        [2025, 8, 11, 'C300', 8]
    ]
     if part == order[3]:
    So sánh mã sản phẩm trong kho (part) với mã sản phẩm trong đơn hàng (order[3]).

    Nếu trùng nhau → đây là đơn hàng của sản phẩm đó.

     order_array[idx] = order[4]
    Ghi số lượng đặt hàng (order[4]) vào đúng vị trí (idx) trong order_array.

    idx bảo đảm thứ tự của phần tử trong mảng order_array khớp với thứ tự của inventory.
    '''
    
    def apply_refill_order(self, orders): # order đi tới -> cập nhật inventory
        # Convert fraction-of-baseline to absolute quantity and add to inventory
        for idx, part in enumerate(self.invt.invt_records.keys()):
            self.invt.invt_records[part]['qty'] += (orders[idx] * self.init_invt_quantities[idx])
    '''Ví dụ minh họa
    Giả sử kho ban đầu:

    init_invt_quantities = [100, 200, 50]
    invt_records = {
        'A100': {'qty': 80},
        'B200': {'qty': 150},
        'C300': {'qty': 40}
    }
    Hôm nay hàng tiếp tế (fraction form):

    orders = [0.5, 0, 0.2]
    Nghĩa là:

    A100: bổ sung 50% số lượng ban đầu → 0.5 × 100 = 50

    B200: bổ sung 0% → 0

    C300: bổ sung 20% số lượng ban đầu → 0.2 × 50 = 10

    Quá trình cập nhật
    idx=0, part='A100': 80 + 50 = 130

    idx=1, part='B200': 150 + 0 = 150

    idx=2, part='C300': 40 + 10 = 50
    
    '''


    def apply_incoming_order(self, orders):
        # Subtract today’s customer demand if enough inventory is available
        for idx, part in enumerate(self.invt.invt_records.keys()):
            if self.invt.invt_records[part]['qty'] >= int(orders[idx]):
                self.invt.invt_records[part]['qty'] -= int(orders[idx])
                            
    def update_incoming_order_queue(self):
        # 1) Generate a new future demand row and append to queue tail
        latest_order = self.reformat_incoming_orders(generate_orders(self.order_path))
        self.incoming_orders = np.append(self.incoming_orders, np.expand_dims(latest_order, axis=0), axis = 0)
        # 2) Pop today’s demand from queue head and apply it
        curr_order = self.incoming_orders[0]
        self.incoming_orders = np.delete(self.incoming_orders, 0, 0)
        self.apply_incoming_order(curr_order)
        
    def update_previous_order_queue(self):
        # Maintain a rolling window of most recent demand (for analytics/demo)
        latest_order = self.incoming_orders[0]
        self.previous_orders = np.append(self.previous_orders, np.expand_dims(latest_order, axis=0), axis = 0)        
        self.previous_orders = np.delete(self.previous_orders, 0, 0)
        
    def update_invt_history_queue(self):
        # Track the first part’s inventory over time for the demo inset plot
        latest_invt = [self.invt.get_invt_quantities()[0]]
        self.invt_history = np.append(self.invt_history, np.expand_dims(latest_invt, axis=0), axis = 0)        
        self.invt_history = np.delete(self.invt_history, 0, 0)
        
    def update_refill_order_queue(self, refill_order, days_out):
        if days_out == self.ship_days:
            # Simulate FIFO advance by one day: append new schedule, pop arrivals
            # Use a single bracket to keep shape as (1, num_parts)
            self.pending_refill_orders = np.append(self.pending_refill_orders, [refill_order], axis=0)
            received_refill_orders = self.pending_refill_orders[0]
            self.pending_refill_orders = np.delete(self.pending_refill_orders, 0, 0)
            self.apply_refill_order(received_refill_orders)  
        else:
            self.pending_refill_orders[days_out] += refill_order   
            # Accumulate scheduled arrivals at the specified offset day
                
    def observation(self):       
        # Build state vector: normalized inventory + flattened pending queue
        invt_part_details = self.invt.get_invt_quantities()          
        invt_obs = invt_part_details / self.init_invt_quantities
        refill_obs = self.pending_refill_orders.flatten()
               
        return np.concatenate((invt_obs, refill_obs), axis = None)
                 
    def step(self, actions):
        # Expects `actions` as 3 vectors: [plane, truck, ship] each of length
        # number_of_parts; values = fraction of baseline to order today.
        self.step_count += 1
        self.update_refill_order_queue(actions[0], self.plane_days)
        self.update_refill_order_queue(actions[1], self.freight_days)
        self.update_refill_order_queue(actions[2], self.ship_days)
        # Apply demand and update histories for plotting/analysis
        self.update_incoming_order_queue()
        self.update_previous_order_queue()
        self.update_invt_history_queue()
        
        next_state = self.observation()
        done = False
        truncated = False
        reward = self.calculate_reward(actions)
        if self.determine_terminate(self.invt.get_invt_quantities()) == True:
            # End episode early if inventory leaves safe band
            done = True
        elif self.step_count == 100000:     
            # Safety truncation to prevent unbounded episodes
            truncated = True

        return next_state, reward, done, truncated, self.step_count
         
    def reset(self):
        # Re-initialize environment to starting conditions and return first state
        self.__init__(self.name, self.invt_path, self.order_path)
        
        return self.observation()
    
    def determine_terminate(self, curr_invt):
        # Terminate if any normalized inventory < 0.2 or > 1.5
        done = False
        projected_invt = curr_invt / self.init_invt_quantities
        if projected_invt.min() < self.min_stop_val or projected_invt.max() > self.max_stop_val:  
            done = True      
    
        return done
    
    def calculate_reward(self, actions):
        # Project inventory forward by applying pending refills and queued demand
        invt_copy = self.invt.get_invt_quantities()

        for i in range(self.ship_days):
            invt_copy += (self.pending_refill_orders[i] * self.init_invt_quantities)   
            invt_copy -= self.incoming_orders[i]
        
        if self.determine_terminate(invt_copy) == True:
            # Heavy penalty if projection would leave safe band
            return -1
        
        reward = 1
        
        for idx, day in enumerate([self.plane_days, self.freight_days, self.ship_days]):
            if self.pending_refill_orders[day - 1] > 0 and actions[idx] > 0:
                # Penalize redundant orders when arrivals already exist at same horizon
                if day == self.plane_days:
                    reward -= 5
                elif day == self.freight_days:
                    reward -= 2
                elif day == self.ship_days:
                    reward -= .5
            else:
                # Encourage spacing of orders (and avoiding unnecessary expedites)
                reward += 3
                
         
        return reward
        
                