# Research Paper Review System - Streamlit UI

A comprehensive web-based interface for evaluating research papers before submission, providing academic quality review, guideline compliance checking, and pre-submission readiness scoring.

## 🚀 Quick Start

### Prerequisites

1. **Python 3.8+**
2. **Ollama** with llama3 model
3. **Required Python packages**

### Installation

1. **Clone or download the project**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Install and start Ollama**:
   ```bash
   # Install Ollama (https://ollama.ai/download)
   
   # Start Ollama server
   ollama serve
   
   # Pull llama3 model (in another terminal)
   ollama pull llama3
   ```

4. **Run the application**:
   ```bash
   python run_app.py
   ```

5. **Open your browser** and navigate to `http://localhost:8501`

## 🎯 Features

### 📤 File Upload
- **Support**: PDF and text files
- **Size limit**: 50MB
- **Preview**: Text file preview before evaluation

### 🏛️ Venue Selection
- **IEEE**: Conferences and journals
- **ACM**: Conferences and journals  
- **Springer**: Conferences and journals
- **Custom**: Other venues

### 🔍 Comprehensive Evaluation

#### **Academic Quality Review**
- **Section-wise analysis**: Abstract, Introduction, Methodology, Results, Conclusion
- **Criteria evaluation**: Clarity, Coherence, Argument Strength, Completeness, Academic Tone
- **Detailed feedback**: Specific suggestions for improvement

#### **Guideline Compliance Check**
- **Venue-specific rules**: IEEE, ACM, Springer formatting requirements
- **Violation detection**: Structural, formatting, citation issues
- **Severity classification**: Critical, High, Medium, Low priority issues
- **Impact explanations**: Why each issue matters for acceptance

#### **Readiness Scoring**
- **Overall score**: 0-100 scale combining academic and compliance metrics
- **Acceptance likelihood**: Very High, High, Medium, Low, Very Low
- **Transparent calculation**: Detailed explanation of scoring methodology
- **Configurable weights**: Customize scoring for different venues

### 📊 Results Display

#### **Overall Assessment**
- **Readiness level**: Excellent, Good, Acceptable, Needs Work, Poor
- **Acceptance chance**: Percentage-based likelihood
- **Key insights**: Strengths and improvement areas
- **Submission recommendation**: Ready to submit or needs work

#### **Detailed Breakdown**
- **Tabbed interface**: Separate tabs for each evaluation component
- **Visual charts**: Score breakdowns and component analysis
- **Priority actions**: Specific recommendations for improvement
- **Export options**: Download results as JSON or text

## 🎨 User Interface

### **Main Layout**
- **Header**: System title and description
- **Sidebar**: Configuration options and system status
- **Main area**: Upload interface and results display

### **Sidebar Controls**
- **Venue selection**: Dropdown with venue options
- **Evaluation options**: Checkboxes for evaluation components
- **Scoring weights**: Adjustable academic/compliance balance
- **System status**: Backend initialization and statistics

### **Results Tabs**
1. **📈 Readiness Score**: Overall score and component breakdown
2. **🎓 Academic Review**: Section-wise academic evaluation
3. **📋 Compliance Report**: Guideline compliance analysis
4. **📄 Detailed Analysis**: Comprehensive insights and recommendations

## 🔧 Configuration

### **Evaluation Options**
- **Academic Quality Review**: Enable/disable academic evaluation
- **Guideline Compliance Check**: Enable/disable compliance checking
- **Readiness Scoring**: Enable/disable overall scoring
- **Detailed Analysis**: Enable comprehensive feedback

### **Scoring Weights**
- **Academic Quality Weight**: 0.1-0.9 (default: 0.6)
- **Guideline Compliance Weight**: Automatically calculated (1.0 - academic)
- **Component weights**: Fine-tune individual scoring components

### **Advanced Options**
- **Custom venues**: Add new publication venues
- **Model selection**: Choose different LLM models
- **Export formats**: JSON, text, or custom reports

## 📈 Scoring System

### **Overall Score Formula**
```
Overall_Score = (Academic_Quality × Academic_Weight) + (Compliance × Compliance_Weight)
```

### **Readiness Levels**
- **Excellent (90-100)**: Very High acceptance chance (85%+)
- **Good (80-89)**: High acceptance chance (65-85%)
- **Acceptable (70-79)**: Medium acceptance chance (40-65%)
- **Needs Work (60-69)**: Low acceptance chance (20-40%)
- **Poor (0-59)**: Very Low acceptance chance (<20%)

### **Academic Components**
- **Clarity** (25%): Writing clarity and readability
- **Coherence** (25%): Logical flow and argument structure
- **Argument Strength** (25%): Strength of research arguments
- **Completeness** (15%): Completeness of research coverage
- **Academic Tone** (10%): Academic writing style

### **Compliance Components**
- **Formatting** (30%): Formatting requirements compliance
- **Structure** (25%): Paper structure compliance
- **Citation** (20%): Citation style compliance
- **Content** (15%): Content requirements compliance
- **Venue-Specific** (10%): Venue-specific requirements

## 🚨 Error Handling

### **Common Issues**

#### **File Upload Problems**
- **Check format**: Only PDF and TXT files supported
- **Check size**: Maximum 50MB file size limit
- **Check corruption**: Ensure file is not corrupted

#### **Backend Issues**
- **Ollama connection**: Ensure Ollama is running
- **Model availability**: Verify llama3 model is installed
- **Dependencies**: Check all required packages are installed

#### **Evaluation Errors**
- **File parsing**: Some PDFs may have parsing issues
- **Timeout**: Large files may take longer to process
- **Memory**: Very large files may cause memory issues

### **Troubleshooting Steps**

1. **Check system status** in sidebar
2. **Verify Ollama is running**: `ollama serve`
3. **Check model availability**: `ollama list`
4. **Restart application** if errors persist
5. **Check logs** for detailed error information

## 📊 System Statistics

The application tracks:
- **Total evaluations**: Number of papers evaluated
- **Success rate**: Percentage of successful evaluations
- **Average scores**: Performance metrics by venue
- **Processing time**: Average evaluation duration
- **Component usage**: Which evaluation components are used most

## 💾 Export Options

### **JSON Export**
- **Complete data**: All evaluation results and metadata
- **Machine-readable**: Easy to parse and process
- **Comprehensive**: Includes all scores and feedback

### **Text Export**
- **Human-readable**: Formatted text report
- **Summary**: Key insights and recommendations
- **Printable**: Suitable for sharing and printing

### **Comprehensive Report**
- **Detailed analysis**: In-depth evaluation report
- **Visual elements**: Charts and graphs
- **Professional**: Publication-ready format

## 🔒 Privacy and Security

- **Local processing**: All evaluation happens locally
- **No data transmission**: Papers never leave your computer
- **Temporary files**: Files are cleaned up after evaluation
- **No tracking**: No usage analytics or data collection

## 🛠️ Development

### **Project Structure**
```
research-paper-reviewer/
├── src/
│   ├── ui/                 # Streamlit UI components
│   ├── agents/             # AI evaluation agents
│   ├── rag/                # RAG system components
│   ├── scoring/            # Readiness scoring system
│   ├── ingestion/         # Document processing
│   └── utils/              # Utility functions
├── tests/                 # Test suite
├── data/                  # Data directories
└── run_app.py            # Application entry point
```

### **Customization**
- **Add new venues**: Update venue configurations
- **Modify scoring**: Adjust weight configurations
- **Extend UI**: Add new evaluation components
- **Custom reports**: Create specialized report formats

## 📞 Support

### **Getting Help**
- **User guide**: Built-in help documentation
- **Troubleshooting**: Common issues and solutions
- **FAQ**: Frequently asked questions
- **Contact**: Support information

### **Community**
- **GitHub**: Report issues and contribute
- **Discussions**: Ask questions and share experiences
- **Documentation**: Detailed technical documentation

## 🔄 Updates

### **Version History**
- **v1.0**: Initial release with core functionality
- **v1.1**: Enhanced UI and additional venues
- **v1.2**: Improved scoring and export options

### **Future Features**
- **Batch processing**: Evaluate multiple papers
- **Custom templates**: User-defined evaluation templates
- **Collaboration**: Share evaluations with colleagues
- **Integration**: Connect with manuscript submission systems

---

**Built with ❤️ using Streamlit, CrewAI, and Ollama**
