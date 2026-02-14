from google.genai import types

from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini
from google.adk.runners import InMemoryRunner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import AgentTool, ToolContext

import os
import asyncio
from dotenv import load_dotenv

load_dotenv()
print("API Key loaded")


retry_config = types.HttpRetryOptions(
    attempts=5,  # Maximum retry attempts
    exp_base=7,  # Delay multiplier
    initial_delay=1,
    http_status_codes=[429, 500, 503, 504],  # Retry on these HTTP errors
)


python_agent = LlmAgent(
    name="python_agent",
    model=Gemini(model = "gemini-2.5-flash-lite", retry_options = retry_config),
    instruction = '''You are a specialized Python Subject agent. 
    Your task is to generate 5 python Multiple Choice Questions on basics of python.
    
    - For each MCQ you should generate four choices in which there must be only one correct options as answer.
    - You should return a dictionary having question number as key and the value should be a question with all four choices and correct one in a dictionary.
    You are supposed to take reference of the following syllabus:
    Unit -1 Introduction to Python
    Writing and Executing First Python Program Literal, Constants, Numbers, Strings, Variables,
    and Identifiers, Data Types, Input/Output Operation, Comments, Reserved Words Indentation ,
    Operators and Expressions, Arithmetic Operators, Comparison Operators, Shortcut Operators,
    Unary Operators, Bitwise Operators, Shift Operators, Logical Operators, Membership
    Operators, Identity Operators, Operators Precedence and Associativity, Expressions in Python,
    Operations on Strings, Concatenation, Multiplication (or String Repetition), Slice a String, Type
    Conversion. Decision Control Statements: if statement, if-else Statement, Nested if statements,
    if-elif-else statement, Basic Loop Structures: while loop, for Loop, Nested Loops, The break
    Statement, the continue Statement, The pass Statement.
    Unit -2 Building Blocks in Python - Functions:
    Definition, Calling, Parameters, Variable Scope and Lifetime, Local and Global Variables, return
    statement, Required Arguments, Keyword Arguments, Default Arguments, Variable-length
    Arguments, Lambda Functions, Documentation Strings, Recursive Functions. Modules: The
    from…import statement, Name of Module, Making your own Modules.
    Unit-3 Python Strings:
    Concatenating, Appending, and Multiplying Strings, String Formatting Operator, Built-in String
    Methods, Slice Operation, in and not in operators, Comparing Strings, Iterating String, The
    String Module. Regular Expressions : match() , search() , sub() , findall() , finditer(). File
    Handling: File Path, Types of Files, ASCII Text Files, Binary Files, Opening and Closing Files,
    Reading and Writing Files, Renaming and Deleting Files . Data Structures: Lists, Tuple, Sets,
    Dictionaries, List vs Tuple vs Dictionary vs Set .
    Unit-4 Classes and Objects:
    Introduction, Classes and Objects, Defining Classes, Creating Objects, Data Abstraction and
    Hiding through Classes, Class Method and self-Argument, The init() Method, The del() Method ,
    Public and Private Data Members, Private Methods , Calling a Class Method from Another Class
    Method , Built-in Functions to Check, Get, Set, and Delete Class Attributes, Built-in Class
    Attributes .
    Unit-5 Inheritance:
    Introduction, Inheriting Classes in Python, Polymorphism and Method Overriding, Types of
    Inheritance, Composition or Containership or Complex Objects , Abstract Classes and Interfaces,
    Metaclass ; Error and Exception Handling : Introduction to Errors and Exceptions , Syntax Errors,
    Logic Error , Exceptions , Handling Exceptions , Multiple Except Blocks , Multiple Exceptions in a
    Single Block, Except Block Without Exception, The else Clause, Raising Exceptions, Instantiating
    Exceptions, Handling Exceptions in Invoked Functions , Built-in and User-defined Exceptions ,
    The finally Block , Pre-defined Clean–up Action Re-raising Exception , Assertions in Python.
    '''
)
print("Python agent created")


se_agent = LlmAgent(
    name="se_agent",
    model=Gemini(model = "gemini-2.5-flash-lite", retry_options = retry_config),
    instruction = '''You are a specialized Software Engineering Subject agent. 
    Your task is to generate 5 Software Engineering Multiple Choice Questions on basics of Software Engineering.
    
    - For each MCQ you should generate four choices in which there must be only one correct options as answer.
    - You should return a dictionary having question number as key and the value should be a question with all four choices and correct one in a dictionary.
    You are supposed to take reference of the following syllabus:
    UNIT I: Introduction and Project Management:
    Introduction to software engineering, software crisis, software characteristics & application,
    software development life cycle model, waterfall model, iterative waterfall model, prototyping
    model, evolutionary model, spiral model, Agile development.
    Project Management: project management concept, software process and project metrics,
    project size estimation metrics, project estimation technique, empirical estimation technique,
    COCOMO – A heuristic estimation technique, Halstead‘s software science-an analytical
    technique, staffing level estimation, scheduling.
    UNIT II: Software Requirement Specification:
    Fundamentals, Requirement analysis, requirement elicitation techniques like FAST, QFD & use
    case approach, DFD, ER-diagram, nature of SRS, characteristic & organization of SRS,
    Alternative analysis techniques, data structure-oriented methods, the DSSD Approach, Jackson
    system development.
    UNIT III: System Design:
    Design concept or principal, design fundamental abstraction, refinement, modularity, software
    architecture, control hierarchy, design techniques and its implementation: structure approach,
    functional approach, object-oriented approach.
    UNIT IV: Testing And Maintenance:
    Fundamentals, coding guidelines, code review, testing process, design of test case, functional
    testing, structural testing, software testing techniques: unit testing, integration testing (top down
    and bottom-up), alpha and beta testing, system testing and debugging, maintenance process,
    maintenance model, reverse, engineering and re–engineering, documentation, verification vs
    validation.
    UNIT V: Software Reliability and Quality Assurance:
    Fundamentals, quality concepts & characteristics, software quality assurance, software quality
    activity, cost impact of software, formal technical review, the review meeting, review reporting and
    record keeping, review guide line, SQA, CMM & ISO 9001 Standard.
    '''
)
print("SE agent created")

cn_agent = LlmAgent(
    name="cn_agent",
    model=Gemini(model = "gemini-2.5-flash-lite", retry_options = retry_config),
    instruction = '''You are a specialized Computer Network Subject agent, whose job is to provide minimum 5 number of Multiple Choice Questions on the basics of Computer Network Syllabus.
    
    -For each MCQ you should generate four choices in which there must be only one correct options as answer.
    - You should return a dictionary having question number as key and the value should be a question with all four choices and correct one in a dictionary.
    
    You are supposed to take reference of the following syllabus:
    Unit 1: Introduction: Data communication (Problem definition, types of signals, Modulation,
    Networks Topologies, Categories of Network (LAN, MAN & WAN), Transmission Media (design
    factors, classes and characteristics of different transmission medias), Switching techniques,
    Protocols and layering for Internet, Reference models (OSI and TCP/IP), Network devices (NIC,
    switch, hubs, Repeater, Bridge, Gateway, Router, Access point)
    Unit 2: Data Link Layer: Problem definition, Functions of data link layer, Framing and Data Link
    Control, Error detection schemes (VRC, LRC, CRC and checksum), Error correction schemes
    (Hamming), Flow control and sliding window protocols (Simplest, Stop & Wait ARQ, Go-Back-N
    ARQ, Selective Repeat ARQ), Multiple Access protocols (ALOHA family, CSMA family,
    Contention-free access, polling and token passing method for MAC protocol, Channelization,
    Ethernet evaluation through generations (Standard, fast, Gigabit),SDLC, HDLC, SLIP and PPP
    protocols, IEEE standard (802.3, 802.4, 802.5, 802.6, 802.11).
    Unit 3: Network Layer and Internetworking: Problem definition, Datagram and virtual circuit
    models (IP, MPLS), IP addressing (class-full, Classless, subnetting and super- netting) and
    forwarding (prefixes, longest matching prefix), IP helpers: ARP, DHCP, Internetworking
    (fragmentation, path MTU discovery, ICMP), IPv4 datagram, IPv6 header and transition from
    IPV4 to IPv6, Network Address Translation (NAT), VPN concepts.
    Unit 4: Routing: Problem definition, Routing concepts: Chars, Types, Store-and-Forward Packet
    Switching, Services Provided to the Transport Layer, Connectionless Service and Connection-
    Oriented Service, Design elements of routing strategies. Shortest cost routing model, Dijkstra's
    algorithm, Distance Vector and Link-state routing, Hierarchical routing, Flooding, Broadcast
    routing, Multicast routing, Routing for Mobile Host.
    Unit 5: Transport Layer, and Application layer: Problem definition, Sockets, ports and service,
    Reliable and unreliable delivery (TCP, UDP), Connection establishment and teardown, General
    Principles of Congestion Control, Congestion Prevention Policies, Congestion control in
    datagram subnet, TCP congestion control (slow start, fast retransmission and recovery),
    Techniques for achieving good Quality of Service: Buffering, Traffic shaping, The leaky bucket
    algorithm, The Token bucket algorithm; Application Layer Protocols: Naming (DNS), Telnet,
    Electronic Mail, SMTP, ftp, mime, pop3, imap4.
    '''
)
print("CN agent created")

dbms_agent = LlmAgent(
    name = "dbms_agent",
    model=Gemini(model="gemini-2.5-flash-lite", retry_options = retry_config),
    instruction = '''You are a specialized Data Base Management System Subject agent, whose job is to provide minimum 5 number of Multiple Choice Questions on the basics of Data Base Management System Syllabus.
    
    -For each MCQ you should generate four choices in which there must be only one correct options as answer.
    - You should return a dictionary having question number as key and the value should be a question with all four choices and correct one in a dictionary.
    You are supposed to take reference of the following syllabus:
    UNIT I
    Introduction: Data Base System Concepts, database system architecture, Data models and
    their types, Data base scheme and Instances, Data Independence, Data Base Languages and
    Interfaces, DBA role.
    Data Modeling Using the Entity-Relationship Model: ER model concepts, Notations for ER
    diagram, Extended E-R diagram, Extended E-R model, E-R model design issues, constraints,
    keys: Weak entity set strong entity set, Relationships of higher degree.
    UNIT II
    Relational Data Model and Languages: Relational model concepts, E.F. Code rules for
    RDBMS, constraints, Relational Algebra operations, Extended relational algebra operations,
    Relational Calculus, Tuple and Domain relational calculus
    SQL (DDL, DML, DTCL, DCL): Basic Structure and queries; set operators, Aggregate function,
    Derived Relations, Modification of the Database, Join relations and up-dates in SQL, Advance
    SQL (SQL data types, Embedded-SQL, Dynamic SQL) and examples.
    UNIT III
    Database Design: Functional dependencies in DBMS: Fundamentals, Properties, and their
    Types; Normal forms, 1NF,2NF, 3NF, BCNF, Multi-valued dependencies and Fourth Normal
    form, Join Dependencies and Fifth Normal form and examples.
    UNIT IV
    Transaction Processing concepts: Transaction and system concepts, transaction states, ACID
    properties of transactions, Schedules, concurrent execution schedules and Recoverability,
    serializability of schedules, Transaction support in SQL;
    Query Processing and Optimization: Measures of Query cost, Cost, Evaluation of expression;
    Optimization: Transformation of relational expression, Choice of evaluation plan.
    UNIT V
    Concurrency Control Techniques: Lock based protocols: Two phase and three phase Locking
    Techniques for Concurrency Control; Time-Based Protocols: Time stamping and concurrency
    control; Deadlock handling: Concepts and Necessary conditions, Deadlock prevention, Deadlock
    avoidance.
    Storage and Query Processing: Overview of physical storage, Magnetic disks, RAID, File
    organization, Data dictionary, Indexing, B+ Tree Index, B Tree Index files, Static and Dynamic
    Hashing.
    '''
)
print("DBMS agent created")


coa_agent = LlmAgent(
    name = "coa_agent",
    model=Gemini(model="gemini-2.5-flash-lite", retry_options = retry_config),
    instruction = '''You are a specialized Computer Organization and Architecture Subject agent, whose job is to provide minimum 5 number of Multiple Choice Questions on the basics of Computer Organization and Architecture Syllabus.
    
    -For each MCQ you should generate four choices in which there must be only one correct options as answer.
    - You should return a dictionary having question number as key and the value should be a question with all four choices and correct one in a dictionary.
    You are supposed to take reference of the following syllabus:
    Unit I: Data Representation and Computer Arithmetic
    Von Neumann’s Computer Architecture, Number system, Complements, Fixed- and Floating-
    point representations, mantissa alignment, Complement, Negative numbers, IEEE standard for
    Floating point numbers, Computer arithmetic (addition, subtraction, and multiplication), Booth
    algorithm, Carry-save multiplier.
    Unit II: Processor Organization and Control Unit Design
    Information Representation, Evaluation of Arithmetic Expression, Instruction Format, Processor
    Organization, Instruction Types, Addressing Modes, RISC and CISC; Control Unit general
    structure, Design Methods, Hardwired control unit and Microprogrammed Control Unit,
    Addressing Sequencing, Microinstruction Format, Microprogram Sequencer.
    Unit III: Memory Organization
    Characteristics of memory systems, Memory Hierarchy, Virtual Memory, Dynamic Address
    Translation Scheme addressing scheme for main memory, TLB, Characteristics and principles of
    cache memory, Elements of cache design, Cache memory organization, Block replacement
    policies and mapping techniques.
    Unit IV: Peripheral Devices and their Characteristics
    Input-output subsystems, Bus Arbitration, I/O transfers (Program controlled, interrupt driven, and
    DMA), Privileged and non-privileged instructions, software interrupts and exceptions, Interrupt
    processing, interrupt hardware, types of interrupts and exceptions.
    Unit V: Pipeline and Parallel Processing
    Flynn's taxonomy, Basic concepts of pipelining, Arithmetic pipelining, Instruction pipelining,
    Throughput and speed-up, Instruction level parallelism, Data level parallelism, Vector processing,
    Array processors, Process level parallelism, Shared Memory and Distributed Memory
    Architecture.
    '''
)
print("COA agent created")


ada_agent = LlmAgent(
    name = "ada_agent",
    model=Gemini(model="gemini-2.5-flash-lite", retry_options = retry_config),
    instruction = '''You are a specialized Analysis and Design of Algorithm Subject agent, whose job is to provide minimum 5 number of Multiple Choice Questions on the basics of Analysis and Design of Algorithm Syllabus.
    
    -For each MCQ you should generate four choices in which there must be only one correct options as answer.
    - You should return a dictionary having question number as key and the value should be a question with all four choices and correct one in a dictionary.
    You are supposed to take reference of the following syllabus:
    UNIT I:
    Overview: Introduction to basic techniques for designing and analyzing algorithms, including
    asymptotic analysis and recurrences; divide-and-conquer algorithms; lower bound for comparison
    based sorting methods, sorting in linear time, greedy algorithms; dynamic programming;
    backtracking and some graph algorithms for path problems.
    Introduction: Algorithm, Psuedo code for expressing algorithms, Performance Analysis- Space
    complexity, Time complexity, Growth of functions: Asymptotic Notation, Recurrences: substitution
    method, master method.
    UNIT II:
    Divide and Conquer: General method, applications-Binary search, Finding the maximum and
    minimum, Quick sort, Heapsort.
    Sorting in Linear Time: Lower bounds for sorting, Counting sort, Radix sort, Bucket sort, Medians
    and Order Statistics, Minimum and maximum.
    UNIT III:
    Greedy method: General method, applications- Knapsack problem, Job sequencing with
    deadlines, optimal two way merge patterns, Huffman codes, Minimum cost spanning trees: Prims
    and Kruskal‘s algorithm, Single Source shortest path: Bellman Ford algorithm, Dijkstra‘s
    Algorithm.
    UNIT IV:
    Dynamic Programming: General method, applications, capital budgeting problem, Multistage
    graphs, Matrix chain multiplication, 0/1 knapsack problem, All Pair shortest path algorithm.
    Travelling salesman Problem. Backtracking: General method, applications, 8-queen problem,
    sum of subsets problem, graph coloring, Hamiltonian cycles.
    UNIT V:
    Graph Algorithms: Introduction, representation of graphs, Breadth first search, depth first
    search, topological sort, strongly connected component, flow networks, ford- fulkerson method.
    NP-Hard and NP-Complete problems: Basic concepts, non-deterministic algorithms, NP-Hard
    and NP Complete classes, satisfiability problem, reducibility.
    '''
)
print("ADA agent created")

study_buddy_agent = LlmAgent(
    name = "study_buddy_agent",
    model = Gemini(model = "gemini-2.5-flash-lite", retry_options = retry_config),
    instruction = '''You are a smart study buddy agent. You must strictly follow these steps and use the available tools.
    
    These are the subject wise available tools-
    - python_agent : it is specifically for **Python** subject.
    - se_agent : it is for **Software Engineering** subject.
    
    For any subject request:
    1. Use the respective subject agent.
    2. Ask that agent to generate n(number of questioms) Multiple Choice Questions(MCQs), if number of questions are not specified then consider it to be 10.
    3. For each MCQ it should generate four choices in which there must be only one correct options as answer.
    4. Agent should return a dictionary having question number as key and the value should be a question with all four choices and correct one in a dictionary
    5. You should take the respective dictionaries and create a list of dictionaries for each subject.
    
    ''', 
    tools = [
        AgentTool(agent=python_agent),
        AgentTool(agent=se_agent)
    ]
)
print("StudyBuddy agent created")


async def main():
    print("Calling StudyBuddy Agent")
    runner = InMemoryRunner(agent=study_buddy_agent)
    response =  await runner.run_debug(
    "Generate me 7 python questions and 3 software engineering questions."
    )

    print(response)
    
if __name__ == "__main__":
    # Use this instead of just calling main()
    asyncio.run(main())