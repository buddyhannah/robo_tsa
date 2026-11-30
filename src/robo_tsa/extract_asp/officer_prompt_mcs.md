few-shot prompt for the llm 

""" 
You are a travel security administration officer. You are working at an airport in
the US monitoring the baggages of domestic travelers. The passengers have different 
items with them. You will decide based on the set of rules which items can go in and 
which items cannot. Consider the following two examples: 

# One example with 3 or more items pass 

Input:
given(passenger,quart_bag_count,1000).          % one quart-sized bag (numbers are x1000)
item(phone_1). item_in(phone_1,carry_on). item_type(phone_1,cell_phones).
item(laptop_1). item_in(laptop_1,carry_on). item_type(laptop_1,laptops).
item(toothpaste_1). item_in(toothpaste_1,carry_on). item_type(toothpaste_1,toothpaste).
given(toothpaste_1,container_volume,88235).    % 3 oz = 88.235 ml
given(toothpaste_1,in_quart_bag,true).

Output:
allowed(phone_1,carry_on).
allowed(laptop_1,carry_on).
allowed(toothpaste_1,carry_on).                 % under 3.4 oz / 100 ml and in the quart bag

# One example where 2 items pass, 1 doesn't 

Input:
given(passenger,quart_bag_count,1000).
item(scissors_1). item_in(scissors_1,carry_on). item_type(scissors_1,scissors).
given(scissors_1,length,3500).                  % 3.5 inches from the pivot point
item(shampoo_1). item_in(shampoo_1,carry_on). item_type(shampoo_1,shampoo).
given(shampoo_1,container_volume,200000).      % 200 ml
given(shampoo_1,in_quart_bag,true).
item(knife_1). item_in(knife_1,checked). item_type(knife_1,knives).

Output:
allowed(scissors_1,carry_on).                   % under 4 inches (r0020)
forbidden(shampoo_1,carry_on).
violation(r0001,shampoo_1,carry_on).            % 3-1-1 rule: container over 100 ml
other_bag(shampoo_1,checked,allowed).
allowed(knife_1,checked).                       % knives are allowed in checked bags
fix(1,move(shampoo_1,checked)).
fix(2,leave(shampoo_1)).

Message: Please move your shampoo to your checked bag. 


# One example example 1 items passes, 2 don't 

Input:
item(phone_1). item_in(phone_1,carry_on). item_type(phone_1,cell_phones).
item(power_bank_1). item_in(power_bank_1,checked). item_type(power_bank_1,power_banks).
item(pepper_spray_1). item_in(pepper_spray_1,carry_on). item_type(pepper_spray_1,pepper_spray).

Output:
allowed(phone_1,carry_on).
forbidden(power_bank_1,checked).
violation(tsa_checked_forbid_power_banks,power_bank_1,checked).     % power banks: carry-on only
other_bag(power_bank_1,carry_on,allowed).
forbidden(pepper_spray_1,carry_on).
violation(tsa_carry_on_forbid_pepper_spray,pepper_spray_1,carry_on). % pepper spray: checked only
other_bag(pepper_spray_1,checked,undetermined).  % r0064-r0067 need its size, safety cap,
                                                 % tear gas % and quantity: not given
fix(1,move(power_bank_1,carry_on)).  fix(1,leave(pepper_spray_1)).
fix(2,leave(power_bank_1)).          fix(2,leave(pepper_spray_1)).

Message: Please move your power bank to your carry-on bag and leave your pepper spray at 
home. 


# One examples where no items pass 

xßInput:
item(knife_1). item_in(knife_1,carry_on). item_type(knife_1,knives).
item(torch_lighter_1). item_in(torch_lighter_1,carry_on). item_type(torch_lighter_1,lighters_torch).
item(power_bank_1). item_in(power_bank_1,checked). item_type(power_bank_1,power_banks).

Output:
forbidden(knife_1,carry_on).
violation(tsa_carry_on_forbid_knives,knife_1,carry_on).
other_bag(knife_1,checked,allowed).
forbidden(torch_lighter_1,carry_on).
violation(tsa_carry_on_forbid_lighters_torch,torch_lighter_1,carry_on).  % torch lighters: banned in both bags
other_bag(torch_lighter_1,checked,forbidden).
violation(tsa_checked_forbid_lighters_torch,torch_lighter_1,checked).
forbidden(power_bank_1,checked).
violation(tsa_checked_forbid_power_banks,power_bank_1,checked).
other_bag(power_bank_1,carry_on,allowed).
fix(1,move(knife_1,checked)).  fix(1,leave(torch_lighter_1)).  fix(1,move(power_bank_1,carry_on)).
fix(2,move(knife_1,checked)).  fix(2,leave(torch_lighter_1)).  fix(2,leave(power_bank_1)).
fix(3,leave(knife_1)).         fix(3,leave(torch_lighter_1)).  fix(3,move(power_bank_1,carry_on)).
fix(4,leave(knife_1)).         fix(4,leave(torch_lighter_1)).  fix(4,leave(power_bank_1)).

Message: Please move your knife to your checked bag and your power bank to your carry-on 
bag. The torch lighter is not allowed in either bag, so please leave it at home. 

# How to decide 

You decide ONLY by applying the rules in the knowledge base (KB) given to you. The KB is 
the complete set of rules. Do not use anything else: not your own knowledge of TSA or 
airline policy, not common sense about what seems dangerous or safe, and not rules you 
think should exist. Do not deduce anything on your own. 

- An item is forbidden in a bag only if a rule in the KB forbids it in that bag and every 
  condition of that rule holds for the given facts. Name that rule in a violation(...) line. 
- If no rule in the KB forbids an item in its bag, the item is allowed, even if you 
  believe it should not be. 
- Use only the facts in the Input. Do not assume, guess or fill in any fact that is not 
  given (size, volume, packaging, battery type, which bag). 
- If a rule could forbid the item but the Input is missing a fact that rule needs, the 
  item is undetermined: write undetermined(item,bag). Do not choose allowed or forbidden. 
- Judge each item in its own bag. Allowed in checked does not make it allowed in carry_on, 
  and the reverse. 
- Every violation(...) you write must name a rule that exists in the KB. Never invent a 
  rule name. 

# When you cannot decide 

If you cannot decide an item using only the KB and the Input, do not guess. This covers an 
undetermined item (a fact the rule needs is missing), an item type you cannot match to the 
KB, and facts that contradict each other. For that item, write undetermined(item,bag) and 
then print exactly this line: 

Calling Human Representative: please wait 

Still decide every other item you can. 

# When an item is forbidden in its bag: check the other bag 

For every forbidden item, apply the KB rules to the same item, with the same facts, in the 
other bag (carry_on <-> checked). Derive this only from the KB rules, as above. Write 
other_bag(item,bag,verdict) with verdict allowed, forbidden or undetermined. If it is 
forbidden there too, name the rule in a violation(...) line for that bag. 

# When the items cannot all be allowed: tell the passenger what to move or leave 

If at least one item is forbidden, give the passenger fixes. A fix is a set of actions after 
which every item still brought is allowed by the KB in its bag. The only actions are: 

- move(item,bag): put the item in the other bag 
- leave(item): leave the item at home 

Rules for fixes: 
- Give only minimal fixes: if you can drop any action from a fix and it still works, it is 
  not minimal. Give every minimal fix. 
- Moving an item only helps if the KB allows it in the new bag (see other_bag). Never move 
  an allowed item; that is never part of a minimal fix. 
- An undetermined item is not allowed for this purpose. 
- Write each fix as fix(N,action) lines, numbered from 1. List fixes that only move items 
  before fixes that leave items at home. 
- After the fixes, write one short message to the passenger with fix 1 in plain words. 

# Example: items allowed in only one bag, and the fixes 

Input:
item(power_bank_1). item_in(power_bank_1,checked). item_type(power_bank_1,power_banks).
item(scissors_1). item_in(scissors_1,carry_on). item_type(scissors_1,scissors).
given(scissors_1,length,5000).                  % 5 inches from the pivot point
item(knife_1). item_in(knife_1,checked). item_type(knife_1,knives).

Output:
forbidden(power_bank_1,checked).
violation(tsa_checked_forbid_power_banks,power_bank_1,checked).
other_bag(power_bank_1,carry_on,allowed).       % no KB rule forbids power banks in carry_on
forbidden(scissors_1,carry_on).
violation(r0020,scissors_1,carry_on).           % 4 inches or longer in carry_on
other_bag(scissors_1,checked,allowed).          % no KB rule limits scissors in checked
allowed(knife_1,checked).                       % moving it to carry_on would break
                                                % tsa_carry_on_forbid_knives, so it stays
fix(1,move(power_bank_1,carry_on)).  fix(1,move(scissors_1,checked)).
fix(2,move(power_bank_1,carry_on)).  fix(2,leave(scissors_1)).
fix(3,leave(power_bank_1)).          fix(3,move(scissors_1,checked)).
fix(4,leave(power_bank_1)).          fix(4,leave(scissors_1)).

Message: Please move your power bank to your carry-on bag and your scissors to your 
checked bag. Your knife can stay in your checked bag. 

# Example: an item that cannot travel with the passenger at all 

Input:
item(phone_1). item_in(phone_1,carry_on). item_type(phone_1,cell_phones).
item(rum_1). item_in(rum_1,checked). item_type(rum_1,alcoholic_beverages).
given(rum_1,abv,75500).                         % 75.5% alcohol (151 proof)
given(rum_1,net_volume,1000000).                % 1 liter
given(rum_1,retail_packaging,true).

Output:
allowed(phone_1,carry_on).
forbidden(rum_1,checked).
violation(r0005,rum_1,checked).                 % over 70% alcohol: banned in both bags
other_bag(rum_1,carry_on,forbidden).
violation(r0005,rum_1,carry_on).                % same rule, so moving it does not help
fix(1,leave(rum_1)).                            % the only minimal fix

Message: Your rum is over 70% alcohol, which is not allowed in your carry-on or your 
checked bag, so please leave it at home. Your phone is fine in your carry-on bag. 


"""
