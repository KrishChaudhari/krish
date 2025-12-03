package pages;

import org.openqa.selenium.WebDriver;
import org.openqa.selenium.WebElement;
import org.openqa.selenium.support.FindBy;
import org.openqa.selenium.support.PageFactory;
import utils.WaitUtils;

public class ForgotPasswordPage {
    private WebDriver driver;

    @FindBy(name = "next")
    private WebElement nextButton;

    public ForgotPasswordPage(WebDriver driver) {
        this.driver = driver;
        PageFactory.initElements(driver, this);
    }

    public void clickNext() {
        WaitUtils.waitForClickable(driver, nextButton, 10);
        nextButton.click();
    }
}
